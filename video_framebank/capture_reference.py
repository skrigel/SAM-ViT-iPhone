"""Capture the real predictor's module boundaries, masks and provenance on a clip."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from coreml_components import load_reference, rotary_keys
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--box", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(4)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = load_reference()
    count = {"image": 0, "attention": 0, "decoder": 0, "memory": 0}

    def save(kind, **arrays):
        i = count[kind]
        count[kind] += 1
        # First, warm-up, eviction and full pointer history boundaries.
        if i in (0, 1, 6, 7, 8, 15, 16, 17):
            np.savez(
                out / f"{kind}_{i:03}.npz",
                **{k: v.detach().cpu().numpy() for k, v in arrays.items()},
            )

    image_orig = model.forward_image

    def image(image):
        result = image_orig(image)
        f = result["backbone_fpn"]
        save("image", image=image, high0=f[0], high1=f[1], pixel=f[2])
        return result

    model.forward_image = image
    attn_orig = model.memory_attention.forward

    def attention(*a, **kw):
        result = attn_orig(*a, **kw)
        cos, sin = rotary_keys(model, kw["num_spatial_mem"], kw["num_obj_ptr_tokens"])
        save(
            "attention",
            pixel=kw["curr"][0].permute(1, 2, 0).reshape(1, 256, 64, 64),
            memory=kw["memory"].transpose(0, 1),
            memory_pos=kw["memory_pos"].transpose(0, 1),
            key_cos=cos,
            key_sin=sin,
            conditioned=result.permute(1, 2, 0).reshape(1, 256, 64, 64),
        )
        return result

    model.memory_attention.forward = attention
    dec_orig = model._forward_sam_heads

    def decoder(*a, **kw):
        result = dec_orig(*a, **kw)
        initial = kw.get("point_inputs") is not None
        p = kw["backbone_features"]
        # Initial export applies no_mem_embed itself.
        if initial:
            p = p - model.no_mem_embed.reshape(1, 256, 1, 1)
        save(
            "decoder",
            pixel=p,
            high0=kw["high_res_features"][0],
            high1=kw["high_res_features"][1],
            coords=kw["point_inputs"]["point_coords"]
            if initial
            else torch.zeros(1, 2, 2),
            initial=torch.tensor(initial),
            masks=result[3],
            high_masks=result[4],
            ptr=result[5],
            score=result[6],
        )
        return result

    model._forward_sam_heads = decoder
    mem_orig = model._encode_new_memory

    def memory(*a, **kw):
        result = mem_orig(*a, **kw)
        save(
            "memory",
            pixel=kw["current_vision_feats"][-1]
            .permute(1, 2, 0)
            .reshape(1, 256, 64, 64),
            mask=kw["pred_masks_high_res"],
            score=kw["object_score_logits"],
            initial=torch.tensor(kw["is_mask_from_pts"]),
            memory=result[0],
            memory_pos=result[1][0],
        )
        return result

    model._encode_new_memory = memory
    with torch.inference_mode():
        state = model.init_state(video_path=args.frames)
        model.add_new_points_or_box(
            state,
            0,
            1,
            box=np.array([float(x) for x in args.box.split(",")], np.float32),
        )
        areas = []
        for index, ids, mask in model.propagate_in_video(state):
            binary = (mask[0, 0] > 0).cpu().numpy()
            Image.fromarray(binary.astype(np.uint8) * 255).save(
                out / f"mask_{index:03}.png"
            )
            areas.append(int(binary.sum()))
            print(f"frame {index}: {areas[-1]} foreground pixels", flush=True)
    import subprocess

    def rev(path):
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
        ).strip()

    root = Path(__file__).parent
    manifest = {
        "torch": torch.__version__,
        "device": "cpu",
        "box": args.box,
        "frames": len(areas),
        "foreground_pixels": areas,
        "memory_int8": False,
        "calls": count,
        "edgetam_commit": rev(root / "third_party/EdgeTAM"),
        "efficientvit_commit": rev(root / "third_party/efficientvit"),
        "adapters_sha256": hashlib.sha256(
            (root / "weights/stage_a_adapters.pt").read_bytes()
        ).hexdigest(),
        "checkpoint_sha256": {
            name: hashlib.sha256((root / path).read_bytes()).hexdigest()
            for name, path in {
                "edgetam": "third_party/EdgeTAM/checkpoints/edgetam.pt",
                "efficientvit_l0": "third_party/efficientvit/assets/checkpoints/efficientvit_sam/efficientvit_sam_l0.pt",
            }.items()
        },
        "frame_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(args.frames).glob("*.jpg"))
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
