"""
dataset.py

Dataset preparation and basic data loader utilities for ISIC -> YOLOv7.

Contains:
- Functions to ensure YOLO-style folders exist
- Optional conversion from binary segmentation masks to YOLO bounding boxes
- A simple PyTorch Dataset (YoloImageDataset) for optional custom training/inspection
"""

from pathlib import Path
import os
import cv2
import numpy as np
from typing import Tuple, Optional, List

def ensure_yolo_structure(dataset_root: str):
    """
    Ensure images/ and labels/ train/val/test exist under dataset_root
    """
    r = Path(dataset_root)
    for base in ["images", "labels"]:
        for split in ["train", "val", "test"]:
            (r / base / split).mkdir(parents=True, exist_ok=True)
    print(f"Ensured YOLO structure under {dataset_root}")

def mask_to_bbox(mask: np.ndarray) -> Optional[Tuple[int,int,int,int]]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None
    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()
    return int(x_min), int(y_min), int(x_max), int(y_max)

def bbox_to_yolo(x_min, y_min, x_max, y_max, img_w, img_h):
    x_center = (x_min + x_max) / 2.0
    y_center = (y_min + y_max) / 2.0
    w = (x_max - x_min)
    h = (y_max - y_min)
    return x_center / img_w, y_center / img_h, w / img_w, h / img_h

def convert_masks_to_labels(images_dir: str, masks_dir: str, labels_out_dir: str, class_id: int = 0):
    images_dir = Path(images_dir)
    masks_dir = Path(masks_dir)
    labels_out_dir = Path(labels_out_dir)
    labels_out_dir.mkdir(parents=True, exist_ok=True)
    image_files = sorted([p for p in images_dir.iterdir() if p.suffix.lower() in [".jpg", ".jpeg", ".png"]])

    for img_path in image_files:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        base = img_path.stem
        # try common mask extensions
        mask_candidates = [masks_dir / (base + ext) for ext in [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"]]
        mask_file = None
        for mc in mask_candidates:
            if mc.exists():
                mask_file = mc
                break
        if mask_file is None:
            continue
        mask = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        _, mask_bin = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        bbox = mask_to_bbox(mask_bin)
        if bbox is None:
            continue
        x_min, y_min, x_max, y_max = bbox
        xc, yc, ww, hh = bbox_to_yolo(x_min, y_min, x_max, y_max, w, h)
        label_path = labels_out_dir / (base + ".txt")
        with open(label_path, "w") as f:
            f.write(f"{class_id} {xc:.6f} {yc:.6f} {ww:.6f} {hh:.6f}\n")

def prepare_isic_for_yolo(dataset_root: str):
    """
    High level function:
    - creates yolo folder structure
    - if labels missing but masks present, convert masks -> labels
    """
    dataset_root = Path(dataset_root)
    ensure_yolo_structure(str(dataset_root))
    images_root = dataset_root / "images"
    masks_root = dataset_root / "masks"
    labels_root = dataset_root / "labels"
    for split in ["train", "val", "test"]:
        labs = labels_root / split
        imgs = images_root / split
        if any(labs.iterdir()):
            print(f"Labels present for {split} - skipping conversion")
            continue
        masks_split = masks_root / split
        if masks_split.exists():
            print(f"Converting masks->YOLO labels for split {split}")
            convert_masks_to_labels(str(imgs), str(masks_split), str(labs), class_id=0)
        else:
            print(f"No masks for {split} at {masks_split}. If you have detection labels, place them in {labs}")

# Optional: a small PyTorch dataset class for inspection / potential custom training
try:
    import torch
    from torch.utils.data import Dataset
    class YoloImageDataset(Dataset):
        def __init__(self, images_dir: str, labels_dir: str, img_size: int = 640, transforms=None):
            self.images_dir = Path(images_dir)
            self.labels_dir = Path(labels_dir)
            self.files = sorted([p for p in self.images_dir.iterdir() if p.suffix.lower() in [".jpg", ".png", ".jpeg"]])
            self.img_size = img_size
            self.transforms = transforms

        def __len__(self):
            return len(self.files)

        def __getitem__(self, idx):
            p = self.files[idx]
            img = cv2.imread(str(p))
            h, w = img.shape[:2]
            # simple resize (not ideal for final training but ok for inspection)
            img_resized = cv2.resize(img, (self.img_size, self.img_size))
            img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
            img_tensor = torch.from_numpy(img_rgb).permute(2,0,1).float() / 255.0
            # read label if exists
            label_file = self.labels_dir / (p.stem + ".txt")
            boxes = []
            if label_file.exists():
                with open(label_file, "r") as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) != 5:
                            continue
                        cid, xc, yc, w_n, h_n = parts
                        boxes.append([int(cid), float(xc), float(yc), float(w_n), float(h_n)])
            return img_tensor, boxes
except Exception:
    # torch not available - dataset class omitted
    pass

if __name__ == "__main__":
    print("dataset.py - helper utilities for ISIC -> YOLO")
