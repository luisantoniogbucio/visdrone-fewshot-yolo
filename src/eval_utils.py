from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from src.config import (
    ACTIVE_CLASS_PROFILE,
    CLASS_PROFILES,
    DATASETS_CFG_DIR,
    FEWSHOT_SIZES,
    MODEL_SPECS,
    RUNS_DIR,
)
from src.dataset_utils import get_profile_dataset_dir


def _cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def measure_fps(
    weights_path: Path,
    image_paths: List[Path],
    imgsz: int = 640,
    device: str = "0",
    warmup: int = 10,
    n_frames: int = 60,
    classes: List[int] | None = None,
) -> Dict[str, float]:
    model = YOLO(str(weights_path))
    imgs = [cv2.imread(str(p)) for p in image_paths[: max(warmup, n_frames)]]
    imgs = [im for im in imgs if im is not None]

    for i in range(min(warmup, len(imgs))):
        model.predict(imgs[i], imgsz=imgsz, device=device, classes=classes, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    n_eval = min(n_frames, len(imgs))
    t0 = time.perf_counter()
    infer_ms_list = []
    for i in range(n_eval):
        res = model.predict(imgs[i], imgsz=imgsz, device=device, classes=classes, verbose=False)
        infer_ms_list.append(res[0].speed["inference"])
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    total_s = time.perf_counter() - t0

    del model
    _cleanup_gpu()

    mean_infer_ms = float(np.mean(infer_ms_list))
    e2e_ms = (total_s / n_eval) * 1000.0
    return {
        "infer_ms": round(mean_infer_ms, 2),
        "e2e_ms": round(e2e_ms, 2),
        "fps_infer": round(1000.0 / mean_infer_ms, 1),
        "fps_e2e": round(1000.0 / e2e_ms, 1),
    }


def evaluate_weights(
    weights_path: Path,
    data_yaml: Path,
    val_images: List[Path],
    imgsz: int = 640,
    batch: int = 16,
    device: str = "0",
    classes: List[int] | None = None,
) -> Dict[str, float]:
    model = YOLO(str(weights_path))
    metrics = model.val(
        data=str(data_yaml),
        imgsz=imgsz,
        batch=batch,
        device=device,
        classes=classes,
        plots=False,
        verbose=False,
    )

    p = float(metrics.box.mp)
    r = float(metrics.box.mr)
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
    ap50 = float(metrics.box.map50)
    map50_95 = float(metrics.box.map)
    val_infer_ms = float(metrics.speed.get("inference", 0.0))

    del model
    _cleanup_gpu()

    fps_stats = measure_fps(
        weights_path=weights_path,
        image_paths=val_images,
        imgsz=imgsz,
        device=device,
        classes=classes,
    )

    return {
        "precision_pct": round(p * 100.0, 2),
        "recall_pct": round(r * 100.0, 2),
        "f1_pct": round(f1 * 100.0, 2),
        "ap50": round(ap50, 4),
        "map50_95": round(map50_95, 4),
        "val_infer_ms": round(val_infer_ms, 2),
        **fps_stats,
    }


def evaluate_all_models(
    profile_name: str = ACTIVE_CLASS_PROFILE,
    sizes: List[int] = FEWSHOT_SIZES,
    imgsz: int = 640,
    device: str = "0",
) -> tuple[List[Dict], List[Dict]]:
    profile = CLASS_PROFILES[profile_name]
    data_yaml = DATASETS_CFG_DIR / f"visdrone_{profile_name}_{max(sizes)}.yaml"
    dataset_dir = get_profile_dataset_dir(profile_name)
    val_images = sorted((dataset_dir / "images" / "val").glob("*.jpg"))
    run_root = RUNS_DIR / f"fewshot_{profile_name}"

    fewshot_rows: List[Dict] = []
    for key, spec in MODEL_SPECS.items():
        for n in sizes:
            run_name = f"{key}_fs_{n}"
            best_pt = run_root / run_name / "weights" / "best.pt"
            if not best_pt.exists():
                raise FileNotFoundError(f"Falta checkpoint: {best_pt}")
            res = evaluate_weights(best_pt, data_yaml, val_images, imgsz=imgsz, device=device)
            fewshot_rows.append({
                "Modelo": spec["display_name"],
                "key": key,
                "Imágenes": n,
                "Precisión (%)": res["precision_pct"],
                "Recall (%)": res["recall_pct"],
                "F1 (%)": res["f1_pct"],
                "AP@50": res["ap50"],
                "mAP@50-95": res["map50_95"],
                "Infer (ms)": res["infer_ms"],
                "FPS (infer)": res["fps_infer"],
                "FPS (e2e)": res["fps_e2e"],
                "weights": str(best_pt),
            })

    base_rows: List[Dict] = []
    coco_classes = profile.get("coco_eval_classes")
    if coco_classes is not None:
        for key, spec in MODEL_SPECS.items():
            res = evaluate_weights(
                spec["base_weights"],
                data_yaml,
                val_images,
                imgsz=imgsz,
                device=device,
                classes=coco_classes,
            )
            base_rows.append({
                "Modelo": spec["display_name"],
                "key": key,
                "Referencia": "Base COCO (sin Few-Shot)",
                "Precisión (%)": res["precision_pct"],
                "Recall (%)": res["recall_pct"],
                "F1 (%)": res["f1_pct"],
                "AP@50": res["ap50"],
                "mAP@50-95": res["map50_95"],
                "Infer (ms)": res["infer_ms"],
                "FPS (infer)": res["fps_infer"],
                "FPS (e2e)": res["fps_e2e"],
                "weights": str(spec["base_weights"]),
            })

    return fewshot_rows, base_rows
