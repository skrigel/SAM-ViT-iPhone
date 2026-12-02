"""Datasets with fixed train / val / test splits.

coco : COCO 2017 instances (what EfficientViT-SAM reports zero-shot box/point mIoU on).
       train2017 is split by image id into train (95%) and val (5%); the official val2017 is the held-out test set.
sa1b : SA-1B (what EfficientViT-SAM / SAM were trained on), as downloaded tar shards extracted to
       <root>/sa_XXXXXX.jpg + .json. Split by image id into train 90% / val 5% / test 5%.

Splits hash the image id, so they are identical on every machine and across resumed runs.
"""

import glob
import hashlib
import json
import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from common import preprocess


def split_of(image_id, fractions):
    """Deterministic split name for an image id, e.g. fractions=(("train", .9), ("val", .05), ("test", .05))."""
    u = int(hashlib.md5(str(image_id).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    acc = 0.0
    for name, frac in fractions:
        acc += frac
        if u < acc:
            return name
    return fractions[-1][0]


def _decode_rle(seg, h, w):
    from pycocotools import mask as mask_utils

    if isinstance(seg, list):  # polygon
        rle = mask_utils.merge(mask_utils.frPyObjects(seg, h, w))
    elif isinstance(seg["counts"], list):  # uncompressed RLE
        rle = mask_utils.frPyObjects(seg, h, w)
    else:
        rle = seg
    return mask_utils.decode(rle)


class SegDataset(Dataset):
    """Yields (encoder image, GT masks, boxes in prompt space, meta). Up to `max_masks` instances per image."""

    def __init__(self, kind, root, split, max_masks=16, min_area=100, limit=None, seed=0):
        self.kind, self.root, self.split, self.max_masks, self.min_area = kind, root, split, max_masks, min_area
        self.rng = random.Random(seed)
        if kind == "coco":
            from pycocotools.coco import COCO

            folder = "val2017" if split == "test" else "train2017"
            self.img_dir = os.path.join(root, folder)
            self.coco = COCO(os.path.join(root, "annotations", f"instances_{folder}.json"))
            ids = sorted(self.coco.getImgIds())
            if split != "test":
                ids = [i for i in ids if split_of(i, (("train", 0.95), ("val", 0.05))) == split]
            # keep images that exist on disk (the ORCD copy of train2017 has 94,011 of 118,287 images: the unzip hit
            # the scratch quota) and have at least one usable instance
            present = set(os.listdir(self.img_dir))
            self.ids = [i for i in ids if self.coco.loadImgs(i)[0]["file_name"] in present and self._coco_anns(i)]
        elif kind == "sa1b":
            files = sorted(glob.glob(os.path.join(root, "**", "sa_*.json"), recursive=True))
            fr = (("train", 0.90), ("val", 0.05), ("test", 0.05))
            self.ids = [f for f in files if split_of(os.path.basename(f), fr) == split]
        else:
            raise ValueError(kind)
        if limit:
            self.ids = self.ids[:limit]

    def _coco_anns(self, img_id):
        anns = self.coco.loadAnns(self.coco.getAnnIds(imgIds=img_id, iscrowd=False))
        return [a for a in anns if a["area"] >= self.min_area]

    def __len__(self):
        return len(self.ids)

    def load(self, idx):
        """Raw image (HxWx3 uint8), masks (M,H,W) uint8, boxes xyxy in pixels (M,4), and an image key."""
        if self.kind == "coco":
            img_id = self.ids[idx]
            info = self.coco.loadImgs(img_id)[0]
            image = np.array(Image.open(os.path.join(self.img_dir, info["file_name"])).convert("RGB"))
            anns = self._coco_anns(img_id)
            key = info["file_name"]
        else:
            with open(self.ids[idx]) as f:
                rec = json.load(f)
            image = np.array(Image.open(self.ids[idx][:-5] + ".jpg").convert("RGB"))
            anns = [a for a in rec["annotations"] if a["area"] >= self.min_area]
            key = os.path.basename(self.ids[idx])[:-5]
        h, w = image.shape[:2]
        if self.split == "train" and len(anns) > self.max_masks:
            anns = self.rng.sample(anns, self.max_masks)
        elif len(anns) > self.max_masks:  # eval: deterministic largest-first subset
            anns = sorted(anns, key=lambda a: -a["area"])[: self.max_masks]
        masks = np.stack([_decode_rle(a["segmentation"], h, w) for a in anns])
        boxes = np.array([[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]] for a in anns], np.float32)
        return image, masks, boxes, key

    def __getitem__(self, idx):
        image, masks, boxes, key = self.load(idx)
        x, resized = preprocess(image)
        return {
            "image": x,
            "masks": torch.from_numpy(masks),
            "boxes": torch.from_numpy(boxes),
            "orig_hw": image.shape[:2],
            "resized_hw": resized,
            "key": key,
        }


def collate(batch):
    return {
        "image": torch.stack([b["image"] for b in batch]),
        "masks": [b["masks"] for b in batch],
        "boxes": [b["boxes"] for b in batch],
        "orig_hw": [b["orig_hw"] for b in batch],
        "resized_hw": [b["resized_hw"] for b in batch],
        "key": [b["key"] for b in batch],
    }
