"""Shared helpers: model loading, BN folding, prompting, losses and metrics for EfficientViT-SAM quantization."""

import os
import sys
import types

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EVIT_ROOT = os.environ.get("EVIT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_party", "efficientvit"))
sys.path.insert(0, os.path.abspath(EVIT_ROOT))

# the repo's Triton RMSNorm kernel is imported at load time but unused by SAM; stub it where Triton is unavailable
try:
    import triton  # noqa: F401
except ImportError:
    _stub = types.ModuleType("efficientvit.models.nn.triton_rms_norm")
    _stub.TritonRMSNorm2dFunc = None
    sys.modules["efficientvit.models.nn.triton_rms_norm"] = _stub

from efficientvit.models.nn.ops import UpSampleLayer  # noqa: E402
from efficientvit.sam_model_zoo import create_efficientvit_sam_model  # noqa: E402

ENCODER_SIZE = 512  # L-series encoder input
PROMPT_SIZE = 1024  # SAM prompt/mask coordinate space
MEAN = torch.tensor([123.675, 116.28, 103.53]).view(3, 1, 1)
STD = torch.tensor([58.395, 57.12, 57.375]).view(3, 1, 1)


def load_model(name="efficientvit-sam-l0", weight_url=None, bilinear=True, fold_bn=True):
    """Load EfficientViT-SAM in deployment form: bilinear upsampling (Core ML has no bicubic) and BN folded into convs."""
    weight_url = weight_url or os.path.join(EVIT_ROOT, f"assets/checkpoints/efficientvit_sam/{name.replace('-', '_')}.pt")
    model = create_efficientvit_sam_model(name, True, weight_url).eval()
    if bilinear:
        for m in model.modules():
            if isinstance(m, UpSampleLayer) and m.mode == "bicubic":
                m.mode = "bilinear"
    if fold_bn:
        fold_batchnorm(model)
    return model


@torch.no_grad()
def fold_batchnorm(model: nn.Module) -> int:
    """Fold every Conv2d -> BatchNorm2d pair (the repo's ConvLayer.conv/.norm) so we quantize the weights that ship."""
    n = 0
    for mod in model.modules():
        conv, norm = getattr(mod, "conv", None), getattr(mod, "norm", None)
        if isinstance(conv, nn.Conv2d) and isinstance(norm, nn.BatchNorm2d):
            scale = norm.weight / torch.sqrt(norm.running_var + norm.eps)
            conv.weight.mul_(scale.view(-1, 1, 1, 1))
            bias = conv.bias if conv.bias is not None else torch.zeros_like(norm.running_mean)
            conv.bias = nn.Parameter((bias - norm.running_mean) * scale + norm.bias)
            mod.norm = nn.Identity()
            n += 1
    return n


def preprocess(image: np.ndarray):
    """HxWx3 uint8 -> (3, 512, 512) normalized padded tensor, and the resized (h, w) in encoder pixels."""
    h, w = image.shape[:2]
    s = ENCODER_SIZE / max(h, w)
    nh, nw = int(h * s + 0.5), int(w * s + 0.5)
    t = torch.from_numpy(image).permute(2, 0, 1).float().unsqueeze(0)
    t = F.interpolate(t, (nh, nw), mode="bilinear", align_corners=False, antialias=True)[0]
    t = (t - MEAN) / STD
    return F.pad(t, (0, ENCODER_SIZE - nw, 0, ENCODER_SIZE - nh)), (nh, nw)


def to_prompt_space(xy: torch.Tensor, orig_hw) -> torch.Tensor:
    """Scale pixel coordinates of the original image into SAM's 1024 prompt space."""
    return xy * (PROMPT_SIZE / max(orig_hw))


def decode(model, emb: torch.Tensor, boxes=None, points=None, labels=None, multimask=False):
    """Decode prompts for ONE image. emb: (1,256,64,64); boxes: (M,4) or points: (M,P,2)+labels (M,P), prompt space.

    Returns low-res mask logits (M, 1 or 3, 256, 256) and IoU predictions."""
    pts = (points, labels) if points is not None else None
    sparse, dense = model.prompt_encoder(points=pts, boxes=boxes, masks=None)
    return model.mask_decoder(
        image_embeddings=emb,
        image_pe=model.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse,
        dense_prompt_embeddings=dense,
        multimask_output=multimask,
    )


def lowres_to_image(logits: torch.Tensor, resized_hw, orig_hw) -> torch.Tensor:
    """(M,1,256,256) logits -> (M, H, W) logits at original resolution, matching EfficientViTSam.postprocess_masks."""
    x = F.interpolate(logits, (PROMPT_SIZE, PROMPT_SIZE), mode="bilinear", align_corners=False)
    s = PROMPT_SIZE / ENCODER_SIZE
    x = x[..., : int(resized_hw[0] * s + 0.5), : int(resized_hw[1] * s + 0.5)]
    return F.interpolate(x, tuple(orig_hw), mode="bilinear", align_corners=False)[:, 0]


def gt_to_lowres(masks: torch.Tensor, orig_hw) -> torch.Tensor:
    """(M,H,W) binary GT -> (M,1,256,256) in the decoder's low-res frame (resize long side to 256, pad)."""
    h, w = orig_hw
    s = 256 / max(h, w)
    nh, nw = int(h * s + 0.5), int(w * s + 0.5)
    x = F.interpolate(masks[:, None].float(), (nh, nw), mode="bilinear", align_corners=False)
    return F.pad(x, (0, 256 - nw, 0, 256 - nh))


def focal_dice_loss(logits, target, focal_w=20.0, dice_w=1.0, alpha=0.25, gamma=2.0):
    """SAM / EfficientViT-SAM training loss (focal:dice = 20:1)."""
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    pt = p * target + (1 - p) * (1 - target)
    focal = (alpha * target + (1 - alpha) * (1 - target)) * (1 - pt) ** gamma * ce
    focal = focal.flatten(1).mean(1)
    inter = (p * target).flatten(1).sum(1)
    dice = 1 - (2 * inter + 1) / (p.flatten(1).sum(1) + target.flatten(1).sum(1) + 1)
    return focal_w * focal + dice_w * dice


def mask_iou(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    pred, gt = pred.flatten(1).bool(), gt.flatten(1).bool()
    inter = (pred & gt).sum(1).float()
    union = (pred | gt).sum(1).float()
    return inter / union.clamp(min=1)


def center_points(masks: torch.Tensor) -> torch.Tensor:
    """One positive click per GT mask: the mask pixel farthest from the boundary (approximated by distance transform)."""
    import cv2

    pts = []
    for m in masks.cpu().numpy().astype(np.uint8):
        d = cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
        y, x = np.unravel_index(d.argmax(), d.shape)
        pts.append((x, y))
    return torch.tensor(pts, dtype=torch.float32)


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.flatten().double(), b.flatten().double()
    return float(a @ b / (a.norm() * b.norm()))
