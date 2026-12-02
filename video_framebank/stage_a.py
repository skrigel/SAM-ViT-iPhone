"""Stage A: align L0 + adapters to EdgeTAM's image-encoder features on SA-1B images (no labels needed).

Loss per FPN level = MSE(student, teacher) / Var(teacher), summed over the three levels. L0 is frozen; only the
adapters train. Resumable (out/last.pt); keeps best.pt (by val loss) and last.pt separately.

  torchrun --nproc_per_node=2 stage_a.py --sa1b <root> --ckpt EdgeTAM/checkpoints/edgetam.pt --out runs/stage_a
"""

import argparse
import glob
import hashlib
import io
import json
import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from l0_edgetam import L0FPNEncoder, adapter_state, build_edgetam

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def split_of(name):
    u = int(hashlib.md5(name.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF  # same rule as sam_quant/data.py
    return "train" if u < 0.90 else ("val" if u < 0.95 else "test")


class SA1BImages(Dataset):
    """SA-1B jpgs as EdgeTAM sees video frames: square-resized to 1024, ImageNet-normalized.
    Reads extracted shards (<root>/sa_xxxxxx/*.jpg) and/or unextracted shard tars (<root>/*.tar)."""

    def __init__(self, root, split, limit=None):
        from tar_data import TarReader

        files = sorted(glob.glob(os.path.join(root, "**", "sa_*.jpg"), recursive=True))
        tars = sorted(glob.glob(os.path.join(root, "*.tar")))
        self.tar = TarReader(tars) if tars else None
        tar_names = sorted(n for n in self.tar.names() if n.endswith(".jpg")) if tars else []
        items = [("file", f) for f in files] + [("tar", n) for n in tar_names]
        self.items = [it for it in items if split_of(os.path.basename(it[1])[:-4] + ".json") == split][: limit or None]
        self.train = split == "train"

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        kind, name = self.items[i]
        src = name if kind == "file" else io.BytesIO(self.tar.read(name))
        im = Image.open(src).convert("RGB").resize((1024, 1024), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255
        if self.train and torch.rand(()) < 0.5:
            x = x.flip(-1)
        return (x - MEAN) / STD


def level_loss(s, t):
    return F.mse_loss(s.float(), t.float()) / t.float().var().clamp(min=1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sa1b", required=True)
    ap.add_argument("--ckpt", required=True, help="EdgeTAM checkpoint (teacher encoder)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=4)
    ap.add_argument("--batch", type=int, default=16, help="per GPU")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val_images", type=int, default=300)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    ddp = "RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl")
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    rank, world = (dist.get_rank(), dist.get_world_size()) if ddp else (0, 1)
    dev = torch.device("cuda", torch.cuda.current_device())
    main_proc = rank == 0
    os.makedirs(args.out, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True

    teacher = build_edgetam(args.ckpt, device=dev).image_encoder.eval().requires_grad_(False)
    student = L0FPNEncoder().to(dev)
    params = [p for p in student.parameters() if p.requires_grad]
    train = SA1BImages(args.sa1b, "train")
    val = SA1BImages(args.sa1b, "val", limit=args.val_images)
    steps = int(args.epochs * len(train) / (args.batch * world))
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    if main_proc:
        print(f"train {len(train)} images, val {len(val)}, {steps} steps, trainable params {sum(p.numel() for p in params) / 1e6:.2f}M", flush=True)

    step, best = 0, float("inf")
    last, bestp = os.path.join(args.out, "last.pt"), os.path.join(args.out, "best.pt")
    if os.path.exists(last):
        ck = torch.load(last, map_location="cpu", weights_only=False)
        if ck["world_size"] != world:
            raise SystemExit(f"refusing to resume: world_size {ck['world_size']} != {world}")
        student.load_state_dict(ck["encoder"], strict=False)
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        step, best = ck["step"], ck["best"]
        if main_proc:
            print(f"resumed at step {step}", flush=True)

    def save(path):
        torch.save({"encoder": adapter_state(student), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step,
                    "best": best, "world_size": world, "args": vars(args)}, path + ".tmp")
        os.replace(path + ".tmp", path)

    @torch.no_grad()
    def evaluate():
        student.eval()
        tot, n, cos = np.zeros(3), 0, np.zeros(3)
        for x in DataLoader(val, batch_size=8, num_workers=4):
            x = x.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                t, s = teacher(x)["backbone_fpn"], student(x)["backbone_fpn"]
            for k in range(3):
                tot[k] += level_loss(s[k], t[k]).item() * len(x)
                cos[k] += F.cosine_similarity(s[k].float().flatten(1), t[k].float().flatten(1)).sum().item()
            n += len(x)
        student.train()
        return {"val_loss": float(tot.sum() / n), "val_loss_levels": (tot / n).round(4).tolist(), "val_cos_levels": (cos / n).round(4).tolist()}

    sampler = DistributedSampler(train, seed=step) if ddp else None
    loader = DataLoader(train, batch_size=args.batch, sampler=sampler, shuffle=sampler is None, num_workers=args.workers,
                        drop_last=True, persistent_workers=True, pin_memory=True)
    log = open(os.path.join(args.out, "log.jsonl"), "a") if main_proc else None
    student.train()
    t0, epoch = time.time(), 0
    while step < steps:
        if sampler:
            sampler.set_epoch(epoch)
        for x in loader:
            x = x.to(dev, non_blocking=True)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                t = teacher(x)["backbone_fpn"]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s = student(x)["backbone_fpn"]
            losses = [level_loss(s[k], t[k]) for k in range(3)]
            loss = sum(losses)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if ddp:
                for p in params:
                    if p.grad is not None:
                        dist.all_reduce(p.grad)
                        p.grad /= world
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            step += 1
            if main_proc and step % 50 == 0:
                rec = {"step": step, "loss": loss.item(), "levels": [round(l.item(), 4) for l in losses],
                       "lr": sched.get_last_lr()[0], "s_per_step": (time.time() - t0) / 50}
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()
                t0 = time.time()
            if step % args.eval_every == 0 or step >= steps:
                if main_proc:
                    res = evaluate()
                    res["step"] = step
                    print("VAL", json.dumps(res), flush=True)
                    log.write(json.dumps({"val": res}) + "\n")
                    log.flush()
                    if res["val_loss"] < best:
                        best = res["val_loss"]
                        save(bestp)
                    save(last)
                if ddp:
                    dist.barrier()
            if step >= steps:
                break
        epoch += 1
    if main_proc:
        print("STAGE_A_DONE", flush=True)
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
