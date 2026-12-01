"""Configuración central y escalable del proyecto (VisDrone2019-DET + Few-Shot YOLO).

Para escalar de 1 clase ('person') a múltiples clases (o a las 10 clases completas
de VisDrone), basta con cambiar `ACTIVE_CLASS_PROFILE` sin modificar el resto
del pipeline de datos, entrenamiento o evaluación.
"""

from pathlib import Path
from typing import Dict, List

# ---------------------------------------------------------------------------
# Rutas principales del proyecto
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = PROJECT_ROOT / "configs"
MODELS_CFG_DIR = CONFIGS_DIR / "models"
DATASETS_CFG_DIR = CONFIGS_DIR / "datasets"
DATA_DIR = PROJECT_ROOT / "data"
WEIGHTS_DIR = PROJECT_ROOT / "weights"
RUNS_DIR = PROJECT_ROOT / "runs"
RESULTS_DIR = PROJECT_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"

# ---------------------------------------------------------------------------
# Definición oficial de las 10 categorías válidas en VisDrone2019-DET
# (categorías 0="ignored regions" y 11="others" se descartan siempre)
# ---------------------------------------------------------------------------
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

# Perfiles de mapeo: raw_visdrone_category_id -> target_yolo_class_id
# Cambiar ACTIVE_CLASS_PROFILE permite escalar a multiclase sin reescribir código.
CLASS_PROFILES: Dict[str, Dict] = {
    "person_only": {
        "description": "Detección aérea de personas (unifica pedestrian + people de VisDrone)",
        "names": {0: "person"},
        "raw_to_target": {
            1: 0,  # pedestrian -> person
            2: 0,  # people     -> person
        },
        # Mapeo equivalente para evaluar los modelos base entrenados en COCO sin reentrenar
        "coco_eval_classes": [0],  # COCO class 0 == person
        "coco_to_target": {0: 0},
    },
    "visdrone_10classes": {
        "description": "Detección multiclase completa de VisDrone2019-DET (10 clases)",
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
        "raw_to_target": {raw_id: raw_id - 1 for raw_id in range(1, 11)},
        "coco_eval_classes": None,
        "coco_to_target": None,
    },
}

# Perfil activo por defecto (recomendación del ayudante: iniciar con 1 clase escalable)
ACTIVE_CLASS_PROFILE: str = "person_only"


def get_active_profile() -> Dict:
    """Devuelve el perfil de clases activo."""
    return CLASS_PROFILES[ACTIVE_CLASS_PROFILE]


# ---------------------------------------------------------------------------
# Matriz experimental Few-Shot (3 arquitecturas × 3 tamaños = 9 entrenamientos)
# ---------------------------------------------------------------------------
FEWSHOT_SIZES: List[int] = [100, 200, 300]
RANDOM_SEED: int = 42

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

# Hiperparámetros comunes de entrenamiento
DEFAULT_TRAIN_PARAMS: Dict = {
    "epochs": 100,
    "imgsz": 640,
    "batch": 8,          # 4vram para mi gpu
    "workers": 4,
    "seed": RANDOM_SEED,
    "deterministic": True,
    "patience": 50,
    "degrees": 15.0,     # Rotaciones moderadas (coherente con Presentación 1)
    "hsv_h": 0.015,
    "hsv_s": 0.7,
    "hsv_v": 0.4,
    "scale": 0.5,
    "fliplr": 0.5,
}
