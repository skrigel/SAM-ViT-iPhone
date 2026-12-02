"""Export FP32 verification packages; fail rather than silently alter unsupported ops."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
from coreml_components import (
    Decoder,
    ImageFeatures,
    MemoryAttention,
    MemoryEncoder,
    load_reference,
)


def components(model):
    return {
        "ImageFeatures": (
            ImageFeatures(model),
            "image",
            ["image"],
            ["high0", "high1", "pixel"],
        ),
        "BoxDecoder": (
            Decoder(model, True),
            "decoder",
            ["pixel", "high0", "high1", "coords"],
            ["masks", "high_masks", "ptr", "score"],
        ),
        "TrackDecoder": (
            Decoder(model, False),
            "decoder",
            ["pixel", "high0", "high1"],
            ["masks", "high_masks", "ptr", "score"],
        ),
        "PromptMemoryEncoder": (
            MemoryEncoder(model, True),
            "memory",
            ["pixel", "mask", "score"],
            ["memory", "memory_pos"],
        ),
        "MemoryEncoder": (
            MemoryEncoder(model, False),
            "memory",
            ["pixel", "mask", "score"],
            ["memory", "memory_pos"],
        ),
        "MemoryAttention": (
            MemoryAttention(model),
            "attention",
            ["pixel", "memory", "memory_pos", "key_cos", "key_sin"],
            ["conditioned"],
        ),
    }


def fixture(root, kind, initial=None):
    for p in sorted(root.glob(f"{kind}_*.npz")):
        a = np.load(p)
        if initial is None or bool(a["initial"]) == initial:
            return p, a
    raise RuntimeError(f"No fixture for {kind}, initial={initial}")


def export_host_constants(model, out):
    # Host state needs the same learned temporal positions and rotary frequencies.
    # Raw little-endian float32 files can be read by Swift without NumPy.
    constants = {
        "memory_temporal_positions": model.maskmem_tpos_enc.detach().numpy(),
        "rotary_key_cos": model.memory_attention.layers[
            0
        ].cross_attn_image.freqs_cis_k.real.numpy(),
        "rotary_key_sin": model.memory_attention.layers[
            0
        ].cross_attn_image.freqs_cis_k.imag.numpy(),
    }
    manifest = {}
    for key, value in constants.items():
        file = key + ".f32"
        value.astype("<f4").tofile(out / file)
        manifest[key] = {
            "file": file,
            "shape": list(value.shape),
            "dtype": "little-endian float32",
        }
    (out / "host-constants.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--component",
        choices=[
            "ImageFeatures",
            "BoxDecoder",
            "TrackDecoder",
            "PromptMemoryEncoder",
            "MemoryEncoder",
            "MemoryAttention",
        ],
    )
    args = ap.parse_args()
    root = Path(args.golden)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.component is None:
        for name in [
            "ImageFeatures",
            "BoxDecoder",
            "TrackDecoder",
            "PromptMemoryEncoder",
            "MemoryEncoder",
            "MemoryAttention",
        ]:
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "--component",
                    name,
                    "--golden",
                    str(root),
                    "--out",
                    str(out),
                ],
                check=True,
            )
        paths = [p for package in out.glob("*.mlpackage") for p in package.rglob("*") if p.is_file()]
        paths += list(out.glob("*.f32")) + list(out.glob("*-validation.json")) + [out / "host-constants.json"]
        manifest = {"format": "framebank-coreml", "precision": "FLOAT32", "minimum_target": "iOS18",
                    "validation": "Per-component fixture parity passed; run sequence validation separately",
                    "files": {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}}
        (out / "bundle-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return
    torch.set_num_threads(4)
    model = load_reference()
    report = {}
    export_host_constants(model, out)
    for name, (module, kind, ins, outs) in components(model).items():
        if args.component and name != args.component:
            continue
        init = (
            True
            if name in ("BoxDecoder", "PromptMemoryEncoder")
            else False
            if name in ("TrackDecoder", "MemoryEncoder")
            else None
        )
        path, data = fixture(root, kind, init)
        inputs = tuple(torch.from_numpy(data[k].copy()) for k in ins)
        module.eval()
        with torch.inference_mode():
            actual = module(*inputs)
            actual = (actual,) if isinstance(actual, torch.Tensor) else actual
            errors = {}
            for key, value in zip(outs, actual):
                ref = data[key]
                pred = value.numpy()
                if not np.isfinite(pred).all():
                    raise RuntimeError(f"{name}/{key}: nonfinite output")
                errors[key] = {
                    "max_abs": float(np.max(abs(pred - ref))),
                    "rmse": float(np.sqrt(np.mean((pred - ref) ** 2))),
                }
                np.testing.assert_allclose(
                    pred,
                    ref,
                    atol=2e-3,
                    rtol=2e-3,
                    err_msg=f"{name}/{key} Python parity",
                )
            print(name, "Python parity:", errors, flush=True)
            traced = torch.jit.trace(module, inputs, check_trace=False)
        types = []
        tokens = (
            ct.RangeDim(lower_bound=516, upper_bound=3648, default=inputs[1].shape[1])
            if name == "MemoryAttention"
            else None
        )
        for key, x in zip(ins, inputs):
            shape = list(x.shape)
            if tokens is not None and key != "pixel":
                shape[1] = tokens
            types.append(ct.TensorType(name=key, shape=tuple(shape), dtype=np.float32))
        package = ct.convert(
            traced,
            inputs=types,
            outputs=[ct.TensorType(name=k, dtype=np.float32) for k in outs],
            convert_to="mlprogram",
            minimum_deployment_target=ct.target.iOS18,
            compute_precision=ct.precision.FLOAT32,
            compute_units=ct.ComputeUnit.CPU_ONLY,
        )
        package.save(str(out / f"{name}.mlpackage"))
        prediction = package.predict({k: data[k] for k in ins})
        core_errors = {}
        for key in outs:
            p = prediction[key]
            ref = data[key]
            core_errors[key] = {
                "max_abs": float(np.max(abs(p - ref))),
                "rmse": float(np.sqrt(np.mean((p - ref) ** 2))),
            }
            if not np.isfinite(p).all():
                raise RuntimeError(f"{name}/{key}: nonfinite Core ML output")
            np.testing.assert_allclose(
                p, ref, atol=5e-3, rtol=5e-3, err_msg=f"{name}/{key} Core ML parity"
            )
        report[name] = {
            "fixture": path.name,
            "inputs": ins,
            "outputs": outs,
            "python": errors,
            "coreml": core_errors,
        }
        (out / f"{name}-validation.json").write_text(
            json.dumps(report[name], indent=2) + "\n"
        )
        print(name, "Core ML parity:", core_errors, flush=True)


if __name__ == "__main__":
    main()
