from pathlib import Path
from typing import Dict, List

import os

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = PROJECT_ROOT / "configs"
MODELS_CFG_DIR = CONFIGS_DIR / "models"
DATA_DIR = PROJECT_ROOT / "data"
# Los YAML de datos se generan dentro de data/datasets/<perfil>/ y NO llevan clave `path`:
# Ultralytics usa entonces la carpeta del propio YAML como raíz, así funcionan en cualquier máquina.
DATASETS_ROOT = DATA_DIR / "datasets"
WEIGHTS_DIR = PROJECT_ROOT / "weights"
RUNS_DIR = PROJECT_ROOT / "runs"
RESULTS_DIR = PROJECT_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"

# Clases válidas de VisDrone2019-DET (0 y 11 se ignoran)
VISDRONE_RAW_CLASSES: Dict[int, str] = {
    1: "pedestrian",
    2: "people",
    3: "bicycle",
    4: "car",
    5: "van",
    6: "truck",
    7: "tricycle",
    8: "awning-tricycle",
    9: "bus",
    10: "motor",
}

CLASS_PROFILES: Dict[str, Dict] = {
    "person_only": {
        "description": "Solo personas (pedestrian + people)",
        "names": {0: "person"},
        "raw_to_target": {1: 0, 2: 0},
        "coco_eval_classes": [0],
        "coco_to_target": {0: 0},
    },
    "person_car": {
        "description": "Personas y autos (pedestrian + people, car)",
        "names": {0: "person", 1: "car"},
        "raw_to_target": {1: 0, 2: 0, 4: 1},
        "coco_eval_classes": [0, 2],
        "coco_to_target": {0: 0, 2: 1},
    },
    "visdrone_10classes": {
        "description": "Las 10 clases de VisDrone",
        "names": {
            0: "pedestrian",
            1: "people",
            2: "bicycle",
            3: "car",
            4: "van",
            5: "truck",
            6: "tricycle",
            7: "awning-tricycle",
            8: "bus",
            9: "motor",
        },
        "raw_to_target": {i: i - 1 for i in range(1, 11)},
        "coco_eval_classes": None,
        "coco_to_target": None,
    },
}

ACTIVE_CLASS_PROFILE: str = "person_only"


def get_active_profile() -> Dict:
    return CLASS_PROFILES[ACTIVE_CLASS_PROFILE]


FEWSHOT_SIZES: List[int] = [100, 200, 300]
RANDOM_SEED: int = 42


def get_data_yaml(profile_name: str, size) -> Path:
    """Ruta del YAML de datos generado por scripts/01_prepare_dataset.py (size = 100, 200, 300 o "full")."""
    return DATASETS_ROOT / profile_name / f"visdrone_{profile_name}_{size}.yaml"


def get_default_device() -> str:
    """CUDA ("0") si existe, después Apple Silicon ("mps") y por último CPU.

    Se puede forzar con la variable de entorno VISDRONE_DEVICE.
    """
    env = os.environ.get("VISDRONE_DEVICE")
    if env:
        return env
    import torch

    if torch.cuda.is_available():
        return "0"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"

MODEL_SPECS: Dict[str, Dict] = {
    "yolo11": {
        "display_name": "YOLO11",
        "base_yaml": MODELS_CFG_DIR / "yolo11Extended.yaml",
        "fewshot_yaml": MODELS_CFG_DIR / "yolo11ExtendedFewShot.yaml",
        "base_weights": WEIGHTS_DIR / "yolo11Extended_best.pt",
        "freeze": 23,
        "base_detect_from": [17, 20, 23],
        "fewshot_detect_from": [28, 30, 32],
    },
    "yolov8": {
        "display_name": "YOLOv8",
        "base_yaml": MODELS_CFG_DIR / "yolov8Extended.yaml",
        "fewshot_yaml": MODELS_CFG_DIR / "yolov8ExtendedFewShot.yaml",
        "base_weights": WEIGHTS_DIR / "yolov8Extended_best.pt",
        "freeze": 22,
        "base_detect_from": [16, 19, 22],
        "fewshot_detect_from": [27, 29, 31],
    },
    "yolov5": {
        "display_name": "YOLOv5",
        "base_yaml": MODELS_CFG_DIR / "yolov5Extended.yaml",
        "fewshot_yaml": MODELS_CFG_DIR / "yolov5ExtendedFewShot.yaml",
        "base_weights": WEIGHTS_DIR / "yolov5Extended_best.pt",
        "freeze": 24,
        "base_detect_from": [18, 21, 24],
        "fewshot_detect_from": [29, 31, 33],
    },
}

DEFAULT_TRAIN_PARAMS: Dict = {
    "epochs": 100,
    "imgsz": 640,
    "batch": 8,
    "workers": 4,
    "seed": RANDOM_SEED,
    "deterministic": True,
    "patience": 100,
    "degrees": 15.0,
    "hsv_h": 0.015,
    "hsv_s": 0.7,
    "hsv_v": 0.4,
    "scale": 0.5,
    "fliplr": 0.5,
}


# Pesos (excluidos de git) publicados como assets de un GitHub Release del repositorio.
# El nombre del asset es plano; la ruta local es la que esperan los scripts y notebooks.
WEIGHTS_RELEASE_TAG: str = "weights-v1"


def weights_manifest(profile_name: str = ACTIVE_CLASS_PROFILE) -> Dict[str, Dict[str, Path]]:
    """{grupo: {nombre_del_asset: ruta_local}} para los pesos base y los 9 few-shot."""
    base = {spec["base_weights"].name: spec["base_weights"] for spec in MODEL_SPECS.values()}
    fewshot = {
        f"{key}_fs_{n}_best.pt": RUNS_DIR / f"fewshot_{profile_name}" / f"{key}_fs_{n}" / "weights" / "best.pt"
        for key in MODEL_SPECS
        for n in FEWSHOT_SIZES
    }
    return {"base": base, "fewshot": fewshot}
