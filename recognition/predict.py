"""
predict.py

Example inference script that:
- uses modules.run_yolov7_detect to create detection images
- optionally displays a few examples inline (use --show when running inside Jupyter)
"""

import argparse
import os
import glob
import matplotlib.pyplot as plt
import cv2
from modules import run_yolov7_detect

def show_examples(results_dir: str, n: int = 5):
    exts = ["*.jpg", "*.jpeg", "*.png"]
    imgs = []
    for e in exts:
        imgs.extend(glob.glob(os.path.join(results_dir, e)))
    imgs = sorted(imgs)
    if len(imgs) == 0:
        print("No images found in", results_dir)
        return
    for p in imgs[:n]:
        img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        plt.figure(figsize=(8,8))
        plt.imshow(img)
        plt.axis("off")
        plt.title(os.path.basename(p))
        plt.show()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True, help="Path to .pt weights (e.g. runs/train/<name>/weights/best.pt)")
    parser.add_argument("--source", required=True, help="Folder of images or single image")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--img_size", type=int, default=640)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--name", type=str, default="isic_infer")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    out_dir = run_yolov7_detect(weights=args.weights,
                                source=args.source,
                                conf_thres=args.conf,
                                img_size=args.img_size,
                                device=args.device,
                                name=args.name)
    print("Detections written to:", out_dir)
    if args.show:
        show_examples(out_dir, n=5)

if __name__ == "__main__":
    main()
