"""Local path helpers for the paper benchmark scripts.

YOLOv8n weights and COCO val2017 images are not in this repository.
Set COCO_DIR, or pass --coco-dir, to a local copy of the collection.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_SRC = REPO_ROOT / "src"


def add_repo_src() -> Path:
    path = str(REPO_SRC)
    if path not in sys.path:
        sys.path.insert(0, path)
    return REPO_SRC


def coco_dir() -> Path:
    raw = os.environ.get("COCO_DIR")
    if not raw:
        raise RuntimeError(
            "Set COCO_DIR or pass --coco-dir to a local COCO val2017 directory. "
            "Expected annotations/instances_val2017.json and images in val500/ or val2017/. "
            "This repository does not redistribute those files."
        )
    p = Path(raw).expanduser().resolve()
    if not p.is_dir():
        raise RuntimeError(f"COCO_DIR is not a directory: {p}")
    return p


def coco_ann() -> Path:
    p = coco_dir() / "annotations" / "instances_val2017.json"
    if not p.is_file():
        raise RuntimeError(
            f"Missing {p}. Point COCO_DIR at a COCO val2017 tree that includes annotations."
        )
    return p


def coco_image(file_name: str) -> Path:
    root = coco_dir()
    for rel in (Path("val500") / file_name, Path("val2017") / file_name, Path(file_name)):
        p = root / rel
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"Image {file_name!r} not found under {root} "
        "(tried val500/, val2017/, and the directory itself)."
    )


def default_model() -> Path:
    env = os.environ.get("YOLOV8N_ONNX")
    if env:
        return Path(env).expanduser().resolve()
    return (REPO_ROOT / "models" / "yolov8n.onnx").resolve()


def set_coco_dir(value: str | None) -> None:
    if value:
        os.environ["COCO_DIR"] = str(Path(value).expanduser())


class _LazyCocoDir(os.PathLike[str]):
    def __fspath__(self) -> str:
        return str(coco_dir())

    def __str__(self) -> str:
        return str(coco_dir())


class _LazyAnn(os.PathLike[str]):
    def __fspath__(self) -> str:
        return str(coco_ann())

    def __str__(self) -> str:
        return str(coco_ann())


D = _LazyCocoDir()
ANN = _LazyAnn()
