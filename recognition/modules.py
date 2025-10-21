"""
modules.py

Model components and helpers for the YOLOv7 Challenge 5 submission.

Contains:
- YOLOv7Wrapper: small class wrapper for loading/running YOLOv7 operations.
- helper functions that call the official yolov7 scripts (train/test/detect) via subprocess.

Design notes:
- This wrapper does NOT re-implement YOLOv7 internals; instead it provides a clean,
  programmatic interface (class + functions) for invoking the official repo scripts.
- If you later want to implement a custom training loop using PyTorch, you can
  add it here as a set of classes/functions representing model components.
"""

import os
import sys
import subprocess
from pathlib import Path
from typing import Optional, List

# By default expects 'yolov7' to be a sibling directory of this file's parent.
DEFAULT_YOLOV7_REPO = str(Path(__file__).resolve().parents[1] / "yolov7")
YOLOV7_REPO_PATH = os.environ.get("YOLOV7_REPO_PATH", DEFAULT_YOLOV7_REPO)


def ensure_yolov7_exists():
    if not os.path.exists(YOLOV7_REPO_PATH):
        raise FileNotFoundError(
            f"Could not find yolov7 repo at {YOLOV7_REPO_PATH}. "
            "Clone the official repo: git clone https://github.com/WongKinYiu/yolov7.git"
        )


class YOLOv7Wrapper:
    """
    High-level wrapper for calling YOLOv7 official scripts.

    Methods:
      - train(...) -> runs yolov7/train.py via subprocess
      - test(...)  -> runs yolov7/test.py via subprocess
      - detect(...) -> runs yolov7/detect.py via subprocess and returns output dir
      - best_weights_path(run_name) -> convenience path to best.pt
    """

    def __init__(self, yolov7_repo_path: Optional[str] = None):
        self.repo = yolov7_repo_path or YOLOV7_REPO_PATH
        ensure_yolov7_exists()

    def _script_path(self, script_name: str) -> str:
        p = os.path.join(self.repo, script_name)
        if not os.path.exists(p):
            raise FileNotFoundError(f"Expected script {script_name} at {p}, but not found.")
        return p

    def train(self,
              data_yaml: str,
              weights: str = "yolov7.pt",
              cfg: Optional[str] = None,
              epochs: int = 50,
              batch_size: int = 8,
              img_size: int = 640,
              device: str = "0",
              name: str = "yolov7_isic",
              extra_args: Optional[List[str]] = None):
        """
        Launch the official yolov7 train.py with sensible defaults.
        Blocks until training finishes (subprocess.check_call).
        """
        train_py = self._script_path("train.py")
        cfg_arg = cfg or os.path.join(self.repo, "cfg", "training", "yolov7.yaml")
        cmd = [
            sys.executable, train_py,
            "--weights", weights,
            "--cfg", cfg_arg,
            "--data", data_yaml,
            "--epochs", str(epochs),
            "--batch-size", str(batch_size),
            "--img", str(img_size), str(img_size),
            "--device", device,
            "--name", name
        ]
        if extra_args:
            cmd += extra_args

        print("Running YOLOv7 train command:")
        print(" ".join(cmd))
        subprocess.check_call(cmd)

    def test(self,
             weights: str,
             data_yaml: str,
             img_size: int = 640,
             device: str = "0",
             task: str = "test"):
        test_py = self._script_path("test.py")
        cmd = [
            sys.executable, test_py,
            "--weights", weights,
            "--data", data_yaml,
            "--img", str(img_size),
            "--task", task,
            "--device", device
        ]
        print("Running YOLOv7 test command:")
        print(" ".join(cmd))
        subprocess.check_call(cmd)

    def detect(self,
               weights: str,
               source: str,
               conf_thres: float = 0.25,
               img_size: int = 640,
               device: str = "0",
               name: str = "detect_out"):
        detect_py = self._script_path("detect.py")
        out_dir = os.path.join("runs", "detect", name)
        cmd = [
            sys.executable, detect_py,
            "--weights", weights,
            "--source", source,
            "--conf", str(conf_thres),
            "--img-size", str(img_size),
            "--device", device,
            "--name", name
        ]
        print("Running YOLOv7 detect command:")
        print(" ".join(cmd))
        subprocess.check_call(cmd)
        return out_dir

    @staticmethod
    def best_weights_path(run_name: str):
        return os.path.join("runs", "train", run_name, "weights", "best.pt")


# convenience functions (module-level)
def run_yolov7_train(*args, **kwargs):
    w = YOLOv7Wrapper()
    return w.train(*args, **kwargs)


def run_yolov7_test(*args, **kwargs):
    w = YOLOv7Wrapper()
    return w.test(*args, **kwargs)


def run_yolov7_detect(*args, **kwargs):
    w = YOLOv7Wrapper()
    return w.detect(*args, **kwargs)


if __name__ == "__main__":
    print("modules.py - YOLOv7 wrapper module")
    print("YOLOv7 repo path:", YOLOV7_REPO_PATH)
