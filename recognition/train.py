"""
train.py

Orchestrator that:
- prepares dataset (mask->bbox if necessary),
- writes data/isic.yaml,
- launches YOLOv7 training via modules.run_yolov7_train,
- after training, attempts to plot losses & metrics (uses YOLOv7 outputs if available).

Usage:
    python train.py --dataset_root /home/groups/comp3710/ISIC2018 --epochs 50 --batch 8 --device 0 --name yolov7_isic_thomas
"""

import argparse
import os
import yaml
import matplotlib.pyplot as plt
from modules import run_yolov7_train, run_yolov7_test, YOLOv7Wrapper
import dataset as ds
from pathlib import Path
import re

def create_data_yaml(dataset_root: str, out_path: str = "data/isic.yaml", nc:int = 1, names:list = None):
    names = names or ["lesion"]
    data = {
        "train": str(Path(dataset_root) / "images" / "train"),
        "val": str(Path(dataset_root) / "images" / "val"),
        "test": str(Path(dataset_root) / "images" / "test"),
        "nc": nc,
        "names": names
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        yaml.dump(data, f)
    print("Wrote", out_path)
    return str(out_path)

def find_results_txt(run_name: str):
    """
    Attempt to find a textual training log produced by YOLOv7. The official repo
    often writes a 'results.txt' or prints epoch lines to stdout that are
    captured under runs/train/<name>/results.png & results.txt (varies).
    This function looks for any .txt under runs/train/<name>/ that look like logs.
    """
    run_dir = Path("runs") / "train" / run_name
    if not run_dir.exists():
        return None
    candidates = list(run_dir.glob("**/*.txt"))
    # prefer a file named results.txt
    for c in candidates:
        if c.name.lower().startswith("results"):
            return str(c)
    # else return first txt
    if candidates:
        return str(candidates[0])
    return None

def parse_losses_from_log(txt_path: str):
    """
    Best-effort parse of epoch lines from YOLO training logs.
    We'll look for lines containing epoch info and losses, e.g.:
    'Epoch 10/50,   box_loss: 0.012, obj_loss: 0.003, cls_loss: 0.000, ...'
    This parser is forgiving: if it can't find structured lines, it returns None.
    """
    if txt_path is None:
        return None
    import numpy as np
    epochs = []
    box = []
    obj = []
    cls = []
    map50 = []
    prec = []
    rec = []
    with open(txt_path, "r") as f:
        for line in f:
            # try to find epoch number
            m = re.search(r"Epoch\s+(\d+)[/\\](\d+)", line)
            if m:
                # sample a few float numbers
                nums = re.findall(r"([a-z_]*loss[:=]?\s*([0-9]*\.[0-9]+))|mAP@0.5[:=]?\s*([0-9]*\.[0-9]+)|Precision[:=]?\s*([0-9]*\.[0-9]+)|Recall[:=]?\s*([0-9]*\.[0-9]+)", line)
                # fallback: parse any floats
                floats = re.findall(r"([0-9]*\.[0-9]+)", line)
                try:
                    epoch_idx = int(m.group(1))
                    epochs.append(epoch_idx)
                except:
                    pass
                # try to parse losses if mentioned
                m_box = re.search(r"box(?:_loss)?[:=]?\s*([0-9]*\.[0-9]+)", line)
                m_obj = re.search(r"obj(?:_loss)?[:=]?\s*([0-9]*\.[0-9]+)", line)
                m_cls = re.search(r"cls(?:_loss)?[:=]?\s*([0-9]*\.[0-9]+)", line)
                m_map = re.search(r"mAP@0.5[:=]?\s*([0-9]*\.[0-9]+)", line)
                m_prec = re.search(r"Precision[:=]?\s*([0-9]*\.[0-9]+)", line)
                m_rec = re.search(r"Recall[:=]?\s*([0-9]*\.[0-9]+)", line)
                if m_box:
                    box.append(float(m_box.group(1)))
                if m_obj:
                    obj.append(float(m_obj.group(1)))
                if m_cls:
                    cls.append(float(m_cls.group(1)))
                if m_map:
                    map50.append(float(m_map.group(1)))
                if m_prec:
                    prec.append(float(m_prec.group(1)))
                if m_rec:
                    rec.append(float(m_rec.group(1)))
    # If we didn't collect any structured data, return None
    if not (box or obj or cls or map50 or prec or rec):
        return None
    return {
        "epochs": epochs if epochs else list(range(1, len(box)+1 if box else 1)),
        "box_loss": box,
        "obj_loss": obj,
        "cls_loss": cls,
        "mAP50": map50,
        "precision": prec,
        "recall": rec
    }

def plot_metrics(parsed: dict, run_name: str):
    import matplotlib.pyplot as plt
    if parsed is None:
        print("No parseable training log found to plot.")
        return
    epochs = parsed.get("epochs", list(range(1, len(parsed.get("box_loss", []))+1)))
    plt.figure(figsize=(10,4))
    if parsed.get("box_loss"):
        plt.plot(epochs[:len(parsed["box_loss"])], parsed["box_loss"], label="box_loss")
    if parsed.get("obj_loss"):
        plt.plot(epochs[:len(parsed["obj_loss"])], parsed["obj_loss"], label="obj_loss")
    if parsed.get("cls_loss"):
        plt.plot(epochs[:len(parsed["cls_loss"])], parsed["cls_loss"], label="cls_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Losses - {run_name}")
    plt.legend()
    out = Path("runs") / "train" / run_name / "training_losses.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out))
    print("Saved loss plot to", out)

    # plot mAP / precision / recall if present
    plt.figure(figsize=(10,4))
    if parsed.get("mAP50"):
        plt.plot(epochs[:len(parsed["mAP50"])], parsed["mAP50"], label="mAP@0.5")
    if parsed.get("precision"):
        plt.plot(epochs[:len(parsed["precision"])], parsed["precision"], label="precision")
    if parsed.get("recall"):
        plt.plot(epochs[:len(parsed["recall"])], parsed["recall"], label="recall")
    plt.xlabel("Epoch")
    plt.ylabel("Metric")
    plt.title(f"Metrics - {run_name}")
    plt.legend()
    out2 = Path("runs") / "train" / run_name / "training_metrics.png"
    plt.savefig(str(out2))
    print("Saved metrics plot to", out2)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--img_size", type=int, default=640)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--weights", type=str, default="yolov7.pt")
    parser.add_argument("--name", type=str, default="yolov7_isic")
    args = parser.parse_args()

    dataset_root = args.dataset_root
    if not Path(dataset_root).exists():
        raise FileNotFoundError(f"Dataset path not found: {dataset_root}")

    # 1. prepare dataset (masks->yolo labels if needed)
    print("Preparing dataset...")
    ds.prepare_isic_for_yolo(dataset_root)

    # 2. create data yaml
    data_yaml = create_data_yaml(dataset_root, out_path="data/isic.yaml", nc=1, names=["lesion"])

    # 3. run training (official yolov7 train script via modules wrapper)
    print("Starting training...")
    run_yolov7_train(
        data_yaml=data_yaml,
        weights=args.weights,
        epochs=args.epochs,
        batch_size=args.batch,
        img_size=args.img_size,
        device=args.device,
        name=args.name
    )

    # 4. try to run test.py on best.pt
    best = YOLOv7Wrapper.best_weights_path(args.name)
    if Path(best).exists():
        print("Running evaluation on best.pt ...")
        run_yolov7_test(weights=best, data_yaml=data_yaml, img_size=args.img_size, device=args.device, task="test")
    else:
        print("Best weights not found at", best)

    # 5. attempt to find results log and plot losses/metrics
    results_txt = find_results_txt(args.name)
    parsed = parse_losses_from_log(results_txt) if results_txt else None
    if parsed:
        plot_metrics(parsed, args.name)
    else:
        # as a fallback, try to copy YOLOv7's results.png if present
        candidate = Path("runs") / "train" / args.name / "results.png"
        if candidate.exists():
            print("Found results.png at", candidate)
        else:
            print("No parsable log or results.png found. Check runs/train/{name} for training artifacts.")

if __name__ == "__main__":
    import argparse
    main()
