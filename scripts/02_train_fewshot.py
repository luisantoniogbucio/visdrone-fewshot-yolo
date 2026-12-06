from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    ACTIVE_CLASS_PROFILE,
    CLASS_PROFILES,
    DEFAULT_TRAIN_PARAMS,
    FEWSHOT_SIZES,
    MODEL_SPECS,
    PROJECT_ROOT,
    RUNS_DIR,
    TABLES_DIR,
    get_data_yaml,
    get_default_device,
)


def _rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def update_train_log(log_path: Path, rec: dict) -> None:
    """Agrega/actualiza la fila de una corrida en el log CSV.

    Una corrida saltada (`status == "skipped"`) no reemplaza a la fila previa, para no perder el
    tiempo de entrenamiento ya registrado.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    prev = pd.read_csv(log_path) if log_path.exists() else pd.DataFrame(columns=list(rec))
    if rec["status"] == "skipped" and (prev["run"] == rec["run"]).any():
        return
    prev = prev[prev["run"] != rec["run"]]
    rows = [r for r in (prev, pd.DataFrame([rec])) if not r.empty]
    pd.concat(rows, ignore_index=True).to_csv(log_path, index=False)


def train_single_run(
    model_key: str,
    size: int,
    profile: str,
    epochs: int,
    batch: int,
    imgsz: int,
    device: str,
    project_dir: Path,
    run_name: str,
    skip_existing: bool = True,
) -> dict:
    spec = MODEL_SPECS[model_key]
    data_yaml = get_data_yaml(profile, size)
    if not data_yaml.exists():
        raise FileNotFoundError(f"No existe {data_yaml}; corre primero scripts/01_prepare_dataset.py")
    if not spec["base_weights"].exists():
        raise FileNotFoundError(
            f"No existe {spec['base_weights']}; descárgalos con: python scripts/00_download.py --weights base"
        )

    best_pt = project_dir / run_name / "weights" / "best.pt"
    if skip_existing and best_pt.exists():
        print(f"[SKIP] {run_name} ya existe en {best_pt}")
        return {
            "run": run_name,
            "modelo": spec["display_name"],
            "imagenes": size,
            "freeze": spec["freeze"],
            "epochs": epochs,
            "minutos": None,
            "status": "skipped",
            "best_pt": _rel(best_pt),
        }

    print(f"\n=== Entrenando {run_name} ({spec['fewshot_yaml'].name}, freeze={spec['freeze']}) ===")
    t0 = time.perf_counter()

    model = YOLO(str(spec["fewshot_yaml"]))
    train_kwargs = {
        **DEFAULT_TRAIN_PARAMS,
        "data": str(data_yaml),
        "pretrained": str(spec["base_weights"]),
        "freeze": spec["freeze"],
        "epochs": epochs,
        "batch": batch,
        "imgsz": imgsz,
        "device": device,
        "project": str(project_dir),
        "name": run_name,
        "exist_ok": True,
    }
    model.train(**train_kwargs)

    elapsed_min = round((time.perf_counter() - t0) / 60.0, 2)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()

    return {
        "run": run_name,
        "modelo": spec["display_name"],
        "imagenes": size,
        "freeze": spec["freeze"],
        "epochs": epochs,
        "minutos": elapsed_min,
        "status": "completed",
        "best_pt": _rel(best_pt),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODEL_SPECS.keys()), choices=list(MODEL_SPECS.keys()))
    parser.add_argument("--sizes", type=int, nargs="+", default=FEWSHOT_SIZES)
    parser.add_argument("--profile", type=str, default=ACTIVE_CLASS_PROFILE, choices=list(CLASS_PROFILES.keys()))
    parser.add_argument("--epochs", type=int, default=DEFAULT_TRAIN_PARAMS["epochs"])
    parser.add_argument("--batch", type=int, default=DEFAULT_TRAIN_PARAMS["batch"])
    parser.add_argument("--imgsz", type=int, default=DEFAULT_TRAIN_PARAMS["imgsz"])
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="'0' (CUDA), 'mps' (Apple Silicon) o 'cpu'. Por defecto se detecta automáticamente.",
    )
    parser.add_argument("--pilot", action="store_true", help="Corrida rápida de 2 épocas con yolo11 y 100 imgs")
    parser.add_argument("--no-skip", action="store_true", help="Reentrenar aunque ya exista best.pt")
    args = parser.parse_args()
    args.device = args.device or get_default_device()
    print(f"Dispositivo: {args.device}")

    if args.pilot:
        project_dir = RUNS_DIR / "pilot"
        res = train_single_run(
            model_key=args.models[0],
            size=args.sizes[0],
            profile=args.profile,
            epochs=2,
            batch=args.batch,
            imgsz=args.imgsz,
            device=args.device,
            project_dir=project_dir,
            run_name=f"pilot_{args.models[0]}_{args.sizes[0]}",
            skip_existing=False,
        )
        print("\nPiloto terminado:", res)
        return

    project_dir = RUNS_DIR / f"fewshot_{args.profile}"
    records = []
    for model_key in args.models:
        for size in args.sizes:
            run_name = f"{model_key}_fs_{size}"
            rec = train_single_run(
                model_key=model_key,
                size=size,
                profile=args.profile,
                epochs=args.epochs,
                batch=args.batch,
                imgsz=args.imgsz,
                device=args.device,
                project_dir=project_dir,
                run_name=run_name,
                skip_existing=not args.no_skip,
            )
            records.append(rec)
            update_train_log(TABLES_DIR / f"train_log_{args.profile}.csv", rec)

    print("\nResumen de corridas:")
    print(pd.DataFrame(records)[["run", "modelo", "imagenes", "epochs", "minutos", "status"]].to_string(index=False))


if __name__ == "__main__":
    main()
