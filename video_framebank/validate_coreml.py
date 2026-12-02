"""Validate exported components on held-out frames and close the temporal feedback loop."""

import argparse
import json
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
from coreml_components import load_reference, rotary_keys
from PIL import Image

SPECS = {
    "ImageFeatures": ("image", ["image"], ["high0", "high1", "pixel"], None),
    "BoxDecoder": (
        "decoder",
        ["pixel", "high0", "high1", "coords"],
        ["masks", "high_masks", "ptr", "score"],
        True,
    ),
    "TrackDecoder": (
        "decoder",
        ["pixel", "high0", "high1"],
        ["masks", "high_masks", "ptr", "score"],
        False,
    ),
    "PromptMemoryEncoder": (
        "memory",
        ["pixel", "mask", "score"],
        ["memory", "memory_pos"],
        True,
    ),
    "MemoryEncoder": (
        "memory",
        ["pixel", "mask", "score"],
        ["memory", "memory_pos"],
        False,
    ),
    "MemoryAttention": (
        "attention",
        ["pixel", "memory", "memory_pos", "key_cos", "key_sin"],
        ["conditioned"],
        None,
    ),
}


class CoreMLRunner:
    """Keep the prior input buffers alive through the next Core ML prediction.

    Core ML's input binder may retain zero-copy NumPy buffers between calls.
    Releasing their final Python owner during binder reset crashed this macOS
    runtime inside libcoremlpython. Drop the old reference after predict returns,
    on the Python thread. This does not modify any tensor values.
    """

    def __init__(self, path):
        self.model = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_ONLY)
        self.previous_inputs = None

    def predict(self, inputs):
        result = self.model.predict(inputs)
        self.previous_inputs = inputs
        return result


def metrics(a, b):
    if a.shape != b.shape or not np.isfinite(a).all():
        raise AssertionError("invalid output shape or nonfinite values")
    d = a.astype(np.float64) - b
    return {"max_abs": float(abs(d).max()), "rmse": float(np.sqrt(np.mean(d * d)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--packages", required=True)
    ap.add_argument("--golden", required=True)
    ap.add_argument("--frames")
    ap.add_argument("--box", default="380,355,890,665")
    ap.add_argument("--out", required=True)
    ap.add_argument("--component", choices=list(SPECS))
    args = ap.parse_args()
    torch.set_num_threads(4)
    packages = {}
    results = {}
    golden = Path(args.golden)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, (kind, ins, outs, initial) in SPECS.items():
        if args.component and name != args.component:
            continue
        package = CoreMLRunner(Path(args.packages) / f"{name}.mlpackage")
        packages[name] = package
        records = []
        for fixture in sorted(golden.glob(f"{kind}_*.npz")):
            data = np.load(fixture)
            if initial is not None and bool(data["initial"]) != initial:
                continue
            prediction = package.predict({k: data[k] for k in ins})
            record = {"fixture": fixture.name, "errors": {}}
            if kind == "attention":
                record["memory_tokens"] = data["memory"].shape[1]
            for key in outs:
                record["errors"][key] = metrics(prediction[key], data[key])
                np.testing.assert_allclose(
                    prediction[key],
                    data[key],
                    atol=5e-3,
                    rtol=5e-3,
                    err_msg=f"{name}/{fixture.name}/{key}",
                )
            records.append(record)
        if not records:
            raise AssertionError(f"No validation fixtures for {name}")
        results[name] = records
        print(name, len(records), "fixtures passed", flush=True)
        (out / "components.json").write_text(json.dumps(results, indent=2) + "\n")
    if not args.frames:
        return
    if args.component:
        raise ValueError("end-to-end requires all components")
    model = load_reference()

    def predict(name, **kw):
        return {
            k: torch.from_numpy(v.copy())
            for k, v in packages[name]
            .predict({k: v.detach().cpu().float().numpy() for k, v in kw.items()})
            .items()
        }

    def image(x):
        r = predict("ImageFeatures", image=x)
        fpn = [r["high0"], r["high1"], r["pixel"]]
        pos = [
            model.image_encoder.position_encoding(torch.zeros(1, 256, *f.shape[-2:]))
            for f in fpn
        ]
        return {"vision_features": fpn[-1], "vision_pos_enc": pos, "backbone_fpn": fpn}

    model.forward_image = image

    def attention(*a, **kw):
        cos, sin = rotary_keys(model, kw["num_spatial_mem"], kw["num_obj_ptr_tokens"])
        r = predict(
            "MemoryAttention",
            pixel=kw["curr"][0].permute(1, 2, 0).reshape(1, 256, 64, 64),
            memory=kw["memory"].transpose(0, 1),
            memory_pos=kw["memory_pos"].transpose(0, 1),
            key_cos=cos,
            key_sin=sin,
        )
        return r["conditioned"].flatten(2).permute(2, 0, 1)

    model.memory_attention.forward = attention

    def decoder(*a, **kw):
        pixel = kw["backbone_features"]
        initial = kw.get("point_inputs") is not None
        inputs = {
            "pixel": pixel,
            "high0": kw["high_res_features"][0],
            "high1": kw["high_res_features"][1],
        }
        if initial:
            inputs["pixel"] = pixel - model.no_mem_embed.reshape(1, 256, 1, 1)
            inputs["coords"] = kw["point_inputs"]["point_coords"]
        r = predict("BoxDecoder" if initial else "TrackDecoder", **inputs)
        return (
            r["masks"],
            r["high_masks"],
            torch.zeros(1, 1),
            r["masks"],
            r["high_masks"],
            r["ptr"],
            r["score"],
        )

    model._forward_sam_heads = decoder

    def memory(*a, **kw):
        r = predict(
            "PromptMemoryEncoder" if kw["is_mask_from_pts"] else "MemoryEncoder",
            pixel=kw["current_vision_feats"][-1]
            .permute(1, 2, 0)
            .reshape(1, 256, 64, 64),
            mask=kw["pred_masks_high_res"],
            score=kw["object_score_logits"],
        )
        return r["memory"], [r["memory_pos"]]

    model._encode_new_memory = memory
    frames = []
    with torch.inference_mode():
        state = model.init_state(video_path=args.frames)
        model.add_new_points_or_box(
            state,
            0,
            1,
            box=np.array([float(x) for x in args.box.split(",")], np.float32),
        )
        for i, _, mask in model.propagate_in_video(state):
            actual = (mask[0, 0] > 0).numpy()
            ref = np.array(Image.open(golden / f"mask_{i:03}.png")) > 0
            union = np.logical_or(actual, ref).sum()
            intersection = np.logical_and(actual, ref).sum()
            iou = float(intersection / max(union, 1))
            agreement = float((actual == ref).mean())
            Image.fromarray(actual.astype(np.uint8) * 255).save(
                out / f"mask_{i:03}.png"
            )
            frames.append({"frame": i, "iou": iou, "pixel_agreement": agreement})
            print("Core ML frame", i, "reference IoU", iou, flush=True)
            if iou < 0.99:
                raise AssertionError(f"Frame {i}: IoU {iou} < 0.99")
    expected_frames = json.loads((golden / "manifest.json").read_text())["frames"]
    if len(frames) != expected_frames:
        raise AssertionError(
            f"Validated {len(frames)} frames, expected {expected_frames}"
        )
    (out / "sequence.json").write_text(
        json.dumps(
            {"compute_units": "CPU_ONLY", "precision": "FLOAT32", "frames": frames},
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
