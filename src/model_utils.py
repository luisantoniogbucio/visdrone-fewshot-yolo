from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import torch
from ultralytics.nn.tasks import DetectionModel

from src.config import MODEL_SPECS, get_active_profile


def inspect_architecture(yaml_path: Path, nc: int, imgsz: int = 640) -> Dict:
    model = DetectionModel(cfg=str(yaml_path), nc=nc, verbose=False)
    model.eval()

    x = torch.zeros(1, 3, imgsz, imgsz)
    with torch.no_grad():
        out = model(x)

    det_layer = model.model[-1]
    strides = det_layer.stride.tolist() if hasattr(det_layer, "stride") else []
    total_params = sum(p.numel() for p in model.parameters())

    return {
        "yaml": yaml_path.name,
        "modules": len(model.model),
        "layer0": type(model.model[0]).__name__,
        "detect_from": list(det_layer.f) if hasattr(det_layer, "f") else [],
        "strides": [int(s) for s in strides],
        "total_params": total_params,
        "forward_ok": out is not None,
    }


def validate_fewshot_transfer(model_key: str, nc: int | None = None, imgsz: int = 640) -> Dict:
    spec = MODEL_SPECS[model_key]
    if nc is None:
        nc = len(get_active_profile()["names"])

    base_ckpt = torch.load(spec["base_weights"], map_location="cpu", weights_only=False)
    base_sd = base_ckpt["model"].state_dict()

    fs_model = DetectionModel(cfg=str(spec["fewshot_yaml"]), nc=nc, verbose=False)
    fs_sd = fs_model.state_dict()

    matched_keys = [k for k, v in base_sd.items() if k in fs_sd and fs_sd[k].shape == v.shape]
    fs_model.load(base_ckpt["model"])

    freeze_n = spec["freeze"]
    freeze_prefixes = tuple(f"model.{i}." for i in range(freeze_n))
    frozen_params = 0
    trainable_params = 0
    for name, p in fs_model.named_parameters():
        if name.startswith(freeze_prefixes):
            p.requires_grad = False
            frozen_params += p.numel()
        else:
            p.requires_grad = True
            trainable_params += p.numel()

    fs_model.eval()
    x = torch.zeros(1, 3, imgsz, imgsz)
    with torch.no_grad():
        preds = fs_model(x)

    base_non_detect = [k for k in base_sd if not k.startswith(f"model.{len(base_ckpt['model'].model) - 1}.")]
    matched_non_detect = [k for k in matched_keys if k in base_non_detect]

    det = fs_model.model[-1]
    return {
        "Modelo": spec["display_name"],
        "Base YAML": spec["base_yaml"].name,
        "FewShot YAML": spec["fewshot_yaml"].name,
        "Capas base": len(base_ckpt["model"].model),
        "Capas FewShot": len(fs_model.model),
        "Freeze": freeze_n,
        "Detect FewShot": str(list(det.f)),
        "Strides": str([int(s) for s in det.stride.tolist()]),
        "Tensores transferidos (sin Detect)": f"{len(matched_non_detect)}/{len(base_non_detect)}",
        "Params totales": frozen_params + trainable_params,
        "Params congelados": frozen_params,
        "Params entrenables": trainable_params,
        "Entrenables (%)": round(100.0 * trainable_params / (frozen_params + trainable_params), 1),
        "Forward OK": preds is not None,
    }


def build_layer_comparison(model_key: str) -> List[Dict]:
    spec = MODEL_SPECS[model_key]
    fs_model = DetectionModel(cfg=str(spec["fewshot_yaml"]), nc=len(get_active_profile()["names"]), verbose=False)
    freeze_n = spec["freeze"]

    rows: List[Dict] = []
    for idx, m in enumerate(fs_model.model):
        n_params = sum(p.numel() for p in m.parameters())
        role = "Congelada (base)" if idx < freeze_n else ("Neck final (libre)" if idx == freeze_n else "Reweighting / Detect")
        rows.append({
            "idx": idx,
            "from": str(m.f),
            "module": type(m).__name__,
            "params": n_params,
            "estado": role,
        })
    return rows
