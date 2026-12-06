from __future__ import annotations

import gc
import os
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO

from src.config import (
    ACTIVE_CLASS_PROFILE,
    CLASS_PROFILES,
    DATASETS_ROOT,
    FEWSHOT_SIZES,
    MODEL_SPECS,
    PROJECT_ROOT,
    RUNS_DIR,
    get_data_yaml,
    get_default_device,
)
from src.dataset_utils import get_profile_dataset_dir


def _build_coco_eval_yaml(profile_name: str, coco_to_target: Dict[int, int], split: str = "val") -> Path:
    if all(k == v for k, v in coco_to_target.items()):
        return get_data_yaml(profile_name, max(FEWSHOT_SIZES))

    src_dir = get_profile_dataset_dir(profile_name)
    eval_dir = DATASETS_ROOT / f"{profile_name}_coco_eval"
    img_link = eval_dir / "images" / split
    lbl_dir = eval_dir / "labels" / split
    lbl_dir.mkdir(parents=True, exist_ok=True)
    img_link.parent.mkdir(parents=True, exist_ok=True)

    real_imgs = (src_dir / "images" / split).resolve()
    rel_target = Path(os.path.relpath(real_imgs, start=img_link.parent))
    if img_link.is_symlink():
        img_link.unlink()
    if not img_link.exists():
        img_link.symlink_to(rel_target)

    target_to_coco = {v: k for k, v in coco_to_target.items()}
    for lbl in (src_dir / "labels" / split).glob("*.txt"):
        out_lines = []
        for ln in lbl.read_text(encoding="utf-8").strip().splitlines():
            parts = ln.split()
            if not parts:
                continue
            tid = int(parts[0])
            if tid in target_to_coco:
                out_lines.append(f"{target_to_coco[tid]} " + " ".join(parts[1:]) + "\n")
        (lbl_dir / lbl.name).write_text("".join(out_lines), encoding="utf-8")

    cache_file = eval_dir / "labels" / f"{split}.cache"
    if cache_file.exists():
        cache_file.unlink()

    split_txt = eval_dir / f"{split}.txt"
    split_txt.write_text((src_dir / f"{split}.txt").read_text(encoding="utf-8"), encoding="utf-8")

    names_80 = {i: f"cls_{i}" for i in range(80)}
    profile_names = CLASS_PROFILES[profile_name]["names"]
    for coco_id, tid in coco_to_target.items():
        names_80[coco_id] = profile_names[tid]

    yml_path = eval_dir / f"visdrone_{profile_name}_coco_eval.yaml"
    cfg = {"train": f"{split}.txt", "val": f"{split}.txt", split: f"{split}.txt", "names": names_80}
    yml_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return yml_path


def _cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _synchronize(device: str) -> None:
    """Espera a que termine el trabajo asíncrono del acelerador antes de tomar tiempos."""
    if str(device) == "mps":
        torch.mps.synchronize()
    elif str(device) != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()


def _rel(path: Path) -> str:
    """Ruta relativa a la raíz del proyecto (evita guardar rutas absolutas de una máquina en los CSV)."""
    try:
        return str(Path(path).resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def measure_fps(
    weights_path: Path,
    image_paths: List[Path],
    imgsz: int = 640,
    device: str | None = None,
    warmup: int = 10,
    n_frames: int = 60,
    classes: List[int] | None = None,
) -> Dict[str, float]:
    device = device or get_default_device()
    model = YOLO(str(weights_path))
    imgs = [cv2.imread(str(p)) for p in image_paths[: max(warmup, n_frames)]]
    imgs = [im for im in imgs if im is not None]

    for i in range(min(warmup, len(imgs))):
        model.predict(imgs[i], imgsz=imgsz, device=device, classes=classes, verbose=False)
    _synchronize(device)

    n_eval = min(n_frames, len(imgs))
    t0 = time.perf_counter()
    infer_ms_list = []
    for i in range(n_eval):
        res = model.predict(imgs[i], imgsz=imgsz, device=device, classes=classes, verbose=False)
        infer_ms_list.append(res[0].speed["inference"])
    _synchronize(device)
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
    device: str | None = None,
    classes: List[int] | None = None,
    split: str = "val",
    max_det: int = 300,
) -> Dict[str, float]:
    device = device or get_default_device()
    model = YOLO(str(weights_path))
    metrics = model.val(
        data=str(data_yaml),
        split=split,
        imgsz=imgsz,
        batch=batch,
        device=device,
        classes=classes,
        max_det=max_det,
        plots=False,
        verbose=False,
    )

    p = float(metrics.box.mp)
    r = float(metrics.box.mr)
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
    ap50 = float(metrics.box.map50)
    map50_95 = float(metrics.box.map)
    val_infer_ms = float(metrics.speed.get("inference", 0.0))
    ap50_per_cls: Dict[int, float] = {}
    if hasattr(metrics.box, "ap_class_index") and hasattr(metrics.box, "ap50"):
        for cid, val in zip(metrics.box.ap_class_index, metrics.box.ap50):
            ap50_per_cls[int(cid)] = round(float(val), 4)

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
        "ap50_per_cls": ap50_per_cls,
        "val_infer_ms": round(val_infer_ms, 2),
        **fps_stats,
    }


def evaluate_all_models(
    profile_name: str = ACTIVE_CLASS_PROFILE,
    sizes: List[int] = FEWSHOT_SIZES,
    imgsz: int = 640,
    device: str | None = None,
    split: str = "val",
    max_det: int = 300,
) -> tuple[List[Dict], List[Dict]]:
    """Evalúa los 9 few-shot y los 3 base sobre `split` ("val" o "test" = VisDrone test-dev)."""
    device = device or get_default_device()
    profile = CLASS_PROFILES[profile_name]
    target_names: Dict[int, str] = profile["names"]
    data_yaml = get_data_yaml(profile_name, max(sizes))
    dataset_dir = get_profile_dataset_dir(profile_name)
    val_images = sorted((dataset_dir / "images" / split).glob("*.jpg"))
    run_root = RUNS_DIR / f"fewshot_{profile_name}"

    fewshot_rows: List[Dict] = []
    for key, spec in MODEL_SPECS.items():
        for n in sizes:
            run_name = f"{key}_fs_{n}"
            best_pt = run_root / run_name / "weights" / "best.pt"
            if not best_pt.exists():
                raise FileNotFoundError(f"Falta checkpoint: {best_pt}")
            res = evaluate_weights(
                best_pt, data_yaml, val_images, imgsz=imgsz, device=device, split=split, max_det=max_det
            )
            row = {
                "Modelo": spec["display_name"],
                "key": key,
                "Imágenes": n,
                "Precisión (%)": res["precision_pct"],
                "Recall (%)": res["recall_pct"],
                "F1 (%)": res["f1_pct"],
                "AP@50": res["ap50"],
                "mAP@50-95": res["map50_95"],
            }
            if len(target_names) > 1:
                for tid, cname in target_names.items():
                    row[f"AP@50 ({cname})"] = res["ap50_per_cls"].get(tid, 0.0)
            row.update({
                "Infer (ms)": res["infer_ms"],
                "FPS (infer)": res["fps_infer"],
                "FPS (e2e)": res["fps_e2e"],
                "weights": _rel(best_pt),
            })
            fewshot_rows.append(row)

    base_rows: List[Dict] = []
    coco_classes = profile.get("coco_eval_classes")
    coco_to_target = profile.get("coco_to_target")
    if coco_classes is not None and coco_to_target is not None:
        coco_yaml = _build_coco_eval_yaml(profile_name, coco_to_target, split=split)
        for key, spec in MODEL_SPECS.items():
            res = evaluate_weights(
                spec["base_weights"],
                coco_yaml,
                val_images,
                imgsz=imgsz,
                device=device,
                classes=coco_classes,
                split=split,
                max_det=max_det,
            )
            row = {
                "Modelo": spec["display_name"],
                "key": key,
                "Referencia": "Base COCO (sin Few-Shot)",
                "Precisión (%)": res["precision_pct"],
                "Recall (%)": res["recall_pct"],
                "F1 (%)": res["f1_pct"],
                "AP@50": res["ap50"],
                "mAP@50-95": res["map50_95"],
            }
            if len(target_names) > 1:
                for coco_id, tid in coco_to_target.items():
                    row[f"AP@50 ({target_names[tid]})"] = res["ap50_per_cls"].get(coco_id, 0.0)
            row.update({
                "Infer (ms)": res["infer_ms"],
                "FPS (infer)": res["fps_infer"],
                "FPS (e2e)": res["fps_e2e"],
                "weights": _rel(spec["base_weights"]),
            })
            base_rows.append(row)

    return fewshot_rows, base_rows
