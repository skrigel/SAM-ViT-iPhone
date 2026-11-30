"""Export the prompt decoder with SAM's mask input, so the previous frame's mask can be passed as a hint.

Same as SAMPromptDecoderFixed (fixed 2-point box prompt, fp16, labels 2/3, coordinates in the 1024 frame) plus:
  mask_input      (1, 1, 256, 256) fp16  low-res mask logits, e.g. the previous frame's chosen `masks` channel
  has_mask_input  (1,)             fp16  1 = use mask_input, 0 = ignore it (then identical to the fixed decoder)
Outputs unchanged: masks (1, 4, 256, 256) logits, iou_predictions (1, 4).

This is how SAM's own ONNX export wires the mask prompt: dense = mask_downscaling(mask) if has_mask else no_mask_embed.

  ../efficientvit/.venv/bin/python video_eval/export_mask_decoder.py \
      --efficientvit ../efficientvit --out video_eval/models/SAMPromptDecoderMask.mlpackage
"""

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn


class MaskDecoderApp(nn.Module):
    def __init__(self, sam):
        super().__init__()
        self.pe = sam.prompt_encoder
        self.decoder = sam.mask_decoder
        self.register_buffer("dense_pe", sam.prompt_encoder.get_dense_pe())

    def forward(self, image_embeddings, point_coords, point_labels, mask_input, has_mask_input):
        coords = (point_coords + 0.5) / 1024.0
        emb = self.pe.pe_layer._pe_encoding(coords)                       # (1, N, 256)
        labels = point_labels.unsqueeze(-1)
        emb = emb * (labels != -1)
        emb = emb + self.pe.not_a_point_embed.weight * (labels == -1)
        for i in range(self.pe.num_point_embeddings):
            emb = emb + self.pe.point_embeddings[i].weight * (labels == i)
        has = has_mask_input.reshape(1, 1, 1, 1)
        dense = (self.pe.mask_downscaling(mask_input) * has
                 + self.pe.no_mask_embed.weight.reshape(1, -1, 1, 1) * (1 - has))
        masks, iou = self.decoder.predict_masks(image_embeddings=image_embeddings, image_pe=self.dense_pe,
                                                sparse_prompt_embeddings=emb, dense_prompt_embeddings=dense)
        return masks, iou


def main():
    import coremltools as ct

    ap = argparse.ArgumentParser()
    ap.add_argument("--efficientvit", required=True, help="path to the efficientvit repo (with the L0 checkpoint)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    root = os.path.abspath(args.efficientvit)
    out = os.path.abspath(args.out)
    sys.path.insert(0, root)
    os.chdir(root)   # the model zoo resolves the checkpoint path relative to the repo
    from efficientvit.sam_model_zoo import create_efficientvit_sam_model

    sam = create_efficientvit_sam_model("efficientvit-sam-l0", pretrained=True).eval()
    model = MaskDecoderApp(sam).eval()

    ex = (torch.randn(1, 256, 64, 64), torch.tensor([[[100.0, 100.0], [600.0, 500.0]]]), torch.tensor([[2.0, 3.0]]),
          torch.randn(1, 1, 256, 256), torch.ones(1))
    with torch.no_grad():
        ref_masks, ref_iou = model(*ex)
    traced = torch.jit.trace(model, ex)
    f16 = np.float16
    ml = ct.convert(
        traced,
        inputs=[ct.TensorType(name="image_embeddings", shape=(1, 256, 64, 64), dtype=f16),
                ct.TensorType(name="point_coords", shape=(1, 2, 2), dtype=f16),
                ct.TensorType(name="point_labels", shape=(1, 2), dtype=f16),
                ct.TensorType(name="mask_input", shape=(1, 1, 256, 256), dtype=f16),
                ct.TensorType(name="has_mask_input", shape=(1,), dtype=f16)],
        outputs=[ct.TensorType(name="masks", dtype=f16), ct.TensorType(name="iou_predictions", dtype=f16)],
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.iOS18,
    )
    ml.short_description = ("EfficientViT-SAM-L0 prompt decoder, fixed 2-point box prompt plus SAM's mask input "
                            "(previous mask as a hint). Same outputs as SAMPromptDecoderFixed.")
    ml.author = "converted from mit-han-lab/efficientvit (Apache-2.0); video_eval/export_mask_decoder.py"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    ml.save(out)

    # Check the Core ML model against PyTorch on the GPU.
    m = ct.models.MLModel(out, compute_units=ct.ComputeUnit.CPU_AND_GPU)
    names = ["image_embeddings", "point_coords", "point_labels", "mask_input", "has_mask_input"]
    o = m.predict({n: t.numpy().astype(f16) for n, t in zip(names, ex)})
    agree = ((o["masks"] > 0) == (ref_masks.numpy() > 0)).mean()
    print(f"saved {out}; mask sign agreement with PyTorch {agree:.4f}, "
          f"iou max diff {np.abs(o['iou_predictions'] - ref_iou.numpy()).max():.3g}")


if __name__ == "__main__":
    main()
