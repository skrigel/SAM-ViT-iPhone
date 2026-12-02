"""EdgeTAM (SAM 2-style video tracker) with EfficientViT-SAM-L0 as its image encoder.

EdgeTAM's image encoder returns three 256-channel FPN levels for a 1024x1024 input (stride 4, 8, 16 -> 256^2, 128^2,
64^2) plus sine position encodings; its memory attention, memory encoder, spatial perceiver and SAM 2 mask decoder
consume only those. L0 (run at 512) has the same three scales: stage 0 (32 ch @ 256^2), stage 1 (64 ch @ 128^2) and its
SAM image embedding (256 ch @ 64^2). Small trainable adapters map each to EdgeTAM's feature space; L0 stays frozen so
the quantized L0 encoders validated for the iPhone app can be reused unchanged.
"""

import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # common.py lives alongside
EDGETAM_ROOT = os.environ.get("EDGETAM_ROOT", os.path.join(HERE, "third_party", "EdgeTAM"))
sys.path.insert(0, os.path.abspath(EDGETAM_ROOT))

from sam2.modeling.position_encoding import PositionEmbeddingSine  # noqa: E402

from common import load_model  # noqa: E402

EDGETAM_CFG = "configs/edgetam.yaml"


class ConvBlock(nn.Module):
    def __init__(self, cin, d=256):
        super().__init__()
        self.proj = nn.Conv2d(cin, d, 1)
        self.body = nn.Sequential(nn.Conv2d(d, d, 3, padding=1, groups=d), nn.GroupNorm(32, d), nn.Conv2d(d, d * 2, 1),
                                  nn.GELU(), nn.Conv2d(d * 2, d, 1))

    def forward(self, x):
        x = self.proj(x)
        return x + self.body(x)


class L0FPNEncoder(nn.Module):
    """Drop-in replacement for EdgeTAM's `image_encoder` (same output dict)."""

    def __init__(self, l0_name="efficientvit-sam-l0", freeze_l0=True, d_model=256):
        super().__init__()
        sam = load_model(l0_name, bilinear=False, fold_bn=False)  # original L0, exactly as the app's encoder
        self.l0 = sam.image_encoder
        self.freeze_l0 = freeze_l0
        if freeze_l0:
            self.l0.requires_grad_(False)
        self.a4 = ConvBlock(32, d_model)    # stage0, 256x256  -> EdgeTAM stride-4 level
        self.a8 = ConvBlock(64, d_model)    # stage1, 128x128  -> stride-8 level
        self.a16 = ConvBlock(256, d_model)  # SAM embedding, 64x64 -> stride-16 level (vision_features)
        self.position_encoding = PositionEmbeddingSine(num_pos_feats=d_model, normalize=True, temperature=10000)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_l0:
            self.l0.eval()  # keep L0's BatchNorm statistics fixed
        return self

    def l0_features(self, x1024):
        # EdgeTAM feeds 1024x1024 ImageNet-normalized frames; L0 uses the same normalization at 512
        x = F.interpolate(x1024, size=(512, 512), mode="bilinear", align_corners=False, antialias=True)
        with torch.set_grad_enabled(not self.freeze_l0 and torch.is_grad_enabled()):
            feats = self.l0.backbone(x)
            emb = self.l0.norm(self.l0.neck(dict(feats))["sam_encoder"])
        return feats["stage0"], feats["stage1"], emb

    def forward(self, x1024):
        s0, s1, emb = self.l0_features(x1024)
        fpn = [self.a4(s0), self.a8(s1), self.a16(emb)]
        pos = [self.position_encoding(f).to(f.dtype) for f in fpn]
        return {"vision_features": fpn[-1], "vision_pos_enc": pos, "backbone_fpn": fpn}


def build_edgetam(ckpt, device="cuda", video=False):
    from hydra import initialize_config_module
    from hydra.core.global_hydra import GlobalHydra

    if not GlobalHydra.instance().is_initialized():
        initialize_config_module("sam2", version_base="1.2")
    if video:
        from sam2.build_sam import build_sam2_video_predictor

        return build_sam2_video_predictor(EDGETAM_CFG, ckpt, device=device)
    from sam2.build_sam import build_sam2

    return build_sam2(EDGETAM_CFG, ckpt, device=device)


def swap_encoder(model, adapters_ckpt=None, device="cuda"):
    """Replace EdgeTAM's encoder with L0 + adapters (loaded from a stage-A/B checkpoint if given)."""
    enc = L0FPNEncoder().to(device)
    if adapters_ckpt:
        sd = torch.load(adapters_ckpt, map_location="cpu", weights_only=False)
        sd = sd.get("encoder", sd)
        missing, unexpected = enc.load_state_dict(sd, strict=False)
        assert not unexpected, unexpected
        assert all(k.startswith("l0.") for k in missing), missing  # only the frozen L0 may be absent
    model.image_encoder = enc
    return model


def adapter_state(enc):
    """Adapters only (L0 weights are the public checkpoint)."""
    return {k: v for k, v in enc.state_dict().items() if not k.startswith("l0.")}
