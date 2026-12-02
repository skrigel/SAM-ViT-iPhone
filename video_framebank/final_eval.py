"""Final evaluation of a tracker variant: DAVIS 2017 val J&F (official semi-supervised protocol), COCO zero-shot
image segmentation (box / 1-click mIoU), and GPU speed. Writes <out>/results.json and <out>/.ok on success.

  python final_eval.py --variant edgetam --out runs/final/edgetam
  python final_eval.py --variant l0 --weights runs/stage_b_v1/best.pt --out runs/final/l0_stage_b
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

from l0_edgetam import EDGETAM_ROOT, build_edgetam, swap_encoder

sys.path.insert(0, os.path.join(EDGETAM_ROOT, "tools"))


def load_weights(model, path):
    """Stage-A checkpoints hold adapters ('encoder'); stage-B ones hold every non-L0 parameter ('model')."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if "model" in ck:
        missing, unexpected = model.load_state_dict(ck["model"], strict=False)
        assert not unexpected, unexpected[:5]
        assert all(k.startswith("image_encoder.l0.") for k in missing), [k for k in missing if not k.startswith("image_encoder.l0.")][:5]
    return ck.get("step")


W8 = False
MEM = {"num_maskmem": 0, "int8": False}


@torch.no_grad()
def w8_rtn(model, skip=()):
    """Simulated int8 weights (symmetric, per output channel, round-to-nearest) on everything that runs per frame
    except L0 stages 0-3, the same rule as our lossless image variant (stage 4 + neck + decoder) plus all memory modules."""
    n = 0
    for name, m in model.named_modules():
        if not isinstance(m, (torch.nn.Linear, torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
            continue
        if name.startswith("image_encoder.") and not any(k in name for k in ("backbone.stages.4", ".neck.", ".a4.", ".a8.", ".a16.")):
            continue
        if any(k in name for k in skip):
            continue
        w = m.weight
        dim = 1 if isinstance(m, torch.nn.ConvTranspose2d) else 0
        red = [d for d in range(w.dim()) if d != dim]
        s = w.abs().amax(dim=red, keepdim=True).clamp(min=1e-8) / 127
        w.copy_((w / s).round().clamp(-127, 127) * s)
        n += 1
    print(f"W8 RTN applied to {n} layers", flush=True)
    return model


def build(variant, weights, video, device):
    m = build_edgetam(os.path.join(EDGETAM_ROOT, "checkpoints", "edgetam.pt"), device=device, video=video)
    if variant == "l0":
        ck = torch.load(weights, map_location="cpu", weights_only=False)
        if isinstance(ck.get("args"), dict) and ck["args"].get("l0native"):
            from l0_native import make_l0_native

            m = make_l0_native(m, device=device)
        else:
            m = swap_encoder(m, weights if "encoder" in ck else None, device=device)
        lin = ck.get("args", {}).get("linear_attn", "") if isinstance(ck.get("args"), dict) else ""
        if lin:
            from linear_attn import swap_linear_attention

            swap_linear_attention(m, lin)
            m.to(device)
        if "model" in ck:
            load_weights(m, weights)
    if W8:
        w8_rtn(m, MEM.get("w8_skip", ()))
    if video and MEM["num_maskmem"]:
        m.num_maskmem = MEM["num_maskmem"]  # keep the N-1 most recent frames (+ prompt frame); their temporal encodings are unchanged
    if video and MEM["int8"]:
        orig = m._encode_new_memory

        def enc_int8(*a, **k):  # the memory bank (the tracker's KV cache) stored as int8, one scale per token
            f, pos = orig(*a, **k)
            s = f.float().abs().amax(-1, keepdim=True).clamp(min=1e-8) / 127
            return ((f.float() / s).round().clamp(-127, 127) * s).to(f.dtype), pos

        m._encode_new_memory = enc_int8
    return m.eval()


@torch.no_grad()
def davis(args, device):
    from vos_inference import vos_inference

    root = args.davis
    pred = build(args.variant, args.weights, True, device)
    out_dir = os.path.join(args.out, "davis_pngs")
    names = open(os.path.join(root, "ImageSets", "2017", "val.txt")).read().split()
    frames, t_total = 0, 0.0
    for v in names:
        n = len(os.listdir(os.path.join(root, "JPEGImages", "480p", v)))
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            vos_inference(pred, os.path.join(root, "JPEGImages", "480p"), os.path.join(root, "Annotations", "480p"), out_dir, v)
        torch.cuda.synchronize()
        t_total += time.perf_counter() - t
        frames += n
    from davis2017.evaluation import DAVISEvaluation

    ev = DAVISEvaluation(davis_root=root, task="semi-supervised", gt_set="val")
    m = ev.evaluate(out_dir)
    J, F = m["J"], m["F"]
    per_seq = {s: float((j + f) / 2) for s, j, f in zip(m["J"]["M_per_object"].keys(), m["J"]["M_per_object"].values(),
                                                       m["F"]["M_per_object"].values())}
    return {"davis17_val_JF": float((np.mean(J["M"]) + np.mean(F["M"])) / 2 * 100), "J": float(np.mean(J["M"]) * 100),
            "F": float(np.mean(F["M"]) * 100), "videos": len(names), "frames": frames,
            "fps_end_to_end": frames / t_total, "per_object_JF": per_seq}


@torch.no_grad()
def coco(args, device):
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from common import center_points, mask_iou
    from data import SegDataset

    model = build(args.variant, args.weights, False, device)
    pred = SAM2ImagePredictor(model)
    ds = SegDataset("coco", args.coco, "test", max_masks=16)
    box, pt = [], []
    for i in range(min(args.coco_images, len(ds))):
        image, masks, boxes, _ = ds.load(i)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred.set_image(image)
            mb, _, _ = pred.predict(box=boxes, multimask_output=False)
            pts = center_points(torch.from_numpy(masks)).numpy()[:, None]
            mp, sc, _ = pred.predict(point_coords=pts, point_labels=np.ones(pts.shape[:2]), multimask_output=True)
        mb = mb.reshape(len(boxes), -1, *mb.shape[-2:])[:, 0]
        mp = mp.reshape(len(boxes), -1, *mp.shape[-2:])
        sc = sc.reshape(len(boxes), -1)
        mp = mp[np.arange(len(boxes)), sc.argmax(1)]
        gt = torch.from_numpy(masks)
        box.append(mask_iou(torch.from_numpy(mb > 0), gt))
        pt.append(mask_iou(torch.from_numpy(mp > 0), gt))
    return {"coco_images": min(args.coco_images, len(ds)), "coco_box_mIoU": float(torch.cat(box).mean() * 100),
            "coco_1click_mIoU": float(torch.cat(pt).mean() * 100)}


@torch.no_grad()
def speed(args, device):
    model = build(args.variant, args.weights, False, device)
    x = torch.randn(1, 3, 1024, 1024, device=device)
    res = {}
    for dtype in ["fp32", "bf16"]:
        ctx = torch.autocast("cuda", dtype=torch.bfloat16, enabled=dtype == "bf16")
        with ctx:
            for _ in range(10):
                model.forward_image(x)
            torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(50):
                model.forward_image(x)
            torch.cuda.synchronize()
        res[f"encoder_ms_{dtype}"] = (time.perf_counter() - t) / 50 * 1000
    res["params_M_total"] = sum(p.numel() for p in model.parameters()) / 1e6
    res["params_M_image_encoder"] = sum(p.numel() for p in model.image_encoder.parameters()) / 1e6
    res["gpu"] = torch.cuda.get_device_name()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["edgetam", "l0"], required=True)
    ap.add_argument("--weights", default="")
    ap.add_argument("--davis", default="", help="DAVIS root (folder containing JPEGImages/)")
    ap.add_argument("--coco", default="", help="COCO root (val2017/ + annotations/)")
    ap.add_argument("--coco_images", type=int, default=1000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num_maskmem", type=int, default=0, help="memory frames incl. the current slot (EdgeTAM default 7)")
    ap.add_argument("--mem_int8", action="store_true", help="store the memory bank as int8 (per-token scale)")
    ap.add_argument("--only", nargs="+", default=["speed", "davis", "coco"])
    ap.add_argument("--w8_skip", default="", help="comma list of module-name substrings kept FP, e.g. .a4.,.a8.,.a16.")
    ap.add_argument("--w8", action="store_true", help="simulated int8 weights on stage 4 + neck + adapters + memory + decoder")
    args = ap.parse_args()
    global W8
    W8 = args.w8
    MEM.update(num_maskmem=args.num_maskmem, int8=args.mem_int8, w8_skip=tuple(k for k in args.w8_skip.split(",") if k))
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda")
    res = {"variant": args.variant, "weights": args.weights, "w8": args.w8, "num_maskmem": args.num_maskmem, "mem_int8": args.mem_int8, "w8_skip": args.w8_skip}
    if args.weights:
        res["weights_step"] = torch.load(args.weights, map_location="cpu", weights_only=False).get("step")
    for name, fn in [(n, f) for n, f in [("speed", speed), ("davis", davis), ("coco", coco)] if n in args.only]:
        t = time.time()
        res.update(fn(args, dev))
        print(f"{name} done in {time.time() - t:.0f}s", flush=True)
        json.dump(res, open(os.path.join(args.out, "results.json"), "w"), indent=1)
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "per_object_JF"}), flush=True)
    open(os.path.join(args.out, ".ok"), "w").write("ok\n")


if __name__ == "__main__":
    main()
