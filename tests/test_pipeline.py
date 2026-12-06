"""Pruebas rápidas (sin GPU ni descargas) del pipeline de datos y del log de entrenamiento.

Ejecutar desde la raíz del proyecto:  python -m pytest -q
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest
import yaml
from PIL import Image

from src import config, dataset_utils

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Formato VisDrone: x, y, w, h, score, categoría, truncamiento, oclusión
ANN_LINES = [
    "10,10,20,40,1,1,0,0",  # pedestrian válido
    "50,50,20,40,1,2,0,1",  # people válido (ocluido)
    "0,0,30,30,0,1,0,0",  # score 0 = región ignorada
    "60,60,30,30,1,4,0,0",  # car: otra clase
    "90,90,1,1,1,1,0,0",  # caja degenerada (< 2 px)
    "180,180,40,40,1,1,1,0",  # se sale de la imagen: se recorta
]


def _make_raw_split(raw_dir: Path, split: str, n_images: int, boxes_per_image) -> None:
    folder = raw_dir / dataset_utils.RAW_SPLIT_FOLDERS[split]
    (folder / "images").mkdir(parents=True)
    (folder / "annotations").mkdir(parents=True)
    for i in range(n_images):
        stem = f"{split}_{i:04d}"
        Image.new("RGB", (200, 200)).save(folder / "images" / f"{stem}.jpg")
        k = boxes_per_image(i)
        lines = [f"{5 + 3 * j},{5 + 3 * j},10,20,1,1,0,0" for j in range(k)]
        (folder / "annotations" / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")


@pytest.fixture()
def tmp_datasets(tmp_path, monkeypatch):
    root = tmp_path / "datasets"
    monkeypatch.setattr(config, "DATASETS_ROOT", root)
    monkeypatch.setattr(dataset_utils, "DATASETS_ROOT", root)
    return tmp_path


def test_conversion_limpia_y_normaliza(tmp_datasets):
    raw = tmp_datasets / "raw"
    folder = raw / dataset_utils.RAW_SPLIT_FOLDERS["val"]
    (folder / "images").mkdir(parents=True)
    (folder / "annotations").mkdir(parents=True)
    Image.new("RGB", (200, 200)).save(folder / "images" / "a.jpg")
    (folder / "annotations" / "a.txt").write_text("\n".join(ANN_LINES), encoding="utf-8")

    df, stats = dataset_utils.convert_split_to_yolo("val", raw_dir=raw)

    assert stats["raw_boxes_total"] == 6
    assert stats["ignored_score0_boxes"] == 1
    assert stats["other_class_boxes"] == 1
    assert stats["degenerate_boxes_dropped"] == 1
    assert stats["clamped_boxes"] == 1
    assert stats["valid_target_boxes"] == 3
    assert int(df.loc[0, "n_occluded"]) == 1

    label = (dataset_utils.get_profile_dataset_dir() / "labels" / "val" / "a.txt").read_text().splitlines()
    rows = [list(map(float, ln.split())) for ln in label]
    assert all(r[0] == 0 for r in rows)
    assert all(0.0 <= v <= 1.0 for r in rows for v in r[1:])
    # caja recortada: de (180,180)-(220,220) a (180,180)-(200,200)
    assert rows[-1][1:] == pytest.approx([0.95, 0.95, 0.1, 0.1])


def test_splits_anidados_con_cuantiles_repetidos(tmp_datasets):
    """Antes fallaba con 'Bin labels must be one fewer than the number of bin edges'."""
    raw = tmp_datasets / "raw"
    # 70 % de las imágenes con 1 persona: los cuantiles se repiten
    _make_raw_split(raw, "train", 40, lambda i: 1 if i < 28 else 2 + i % 5)
    _make_raw_split(raw, "val", 5, lambda i: 3)
    train_df, _ = dataset_utils.convert_split_to_yolo("train", raw_dir=raw)
    val_df, _ = dataset_utils.convert_split_to_yolo("val", raw_dir=raw)

    subsets = dataset_utils.create_nested_fewshot_splits(train_df, val_df, sizes=[10, 20, 30])

    assert [len(subsets[n]) for n in (10, 20, 30)] == [10, 20, 30]
    s10, s20, s30 = (set(subsets[n]["filename"]) for n in (10, 20, 30))
    assert s10 <= s20 <= s30
    # mismo resultado con la misma semilla
    again = dataset_utils.create_nested_fewshot_splits(train_df, val_df, sizes=[10, 20, 30])
    assert list(again[30]["filename"]) == list(subsets[30]["filename"])


def test_yaml_portable_sin_path(tmp_datasets):
    raw = tmp_datasets / "raw"
    _make_raw_split(raw, "train", 12, lambda i: 1 + i % 4)
    _make_raw_split(raw, "val", 3, lambda i: 2)
    _make_raw_split(raw, "test", 3, lambda i: 2)
    train_df, _ = dataset_utils.convert_split_to_yolo("train", raw_dir=raw)
    val_df, _ = dataset_utils.convert_split_to_yolo("val", raw_dir=raw)
    test_df, _ = dataset_utils.convert_split_to_yolo("test", raw_dir=raw)
    dataset_utils.create_nested_fewshot_splits(train_df, val_df, sizes=[4, 8], test_df=test_df)

    yaml_path = config.get_data_yaml("person_only", 8)
    cfg = yaml.safe_load(yaml_path.read_text())
    assert "path" not in cfg
    assert cfg["train"] == "train_8.txt" and cfg["test"] == "test.txt"

    data_utils = pytest.importorskip("ultralytics.data.utils")
    data = data_utils.check_det_dataset(str(yaml_path))
    assert Path(data["path"]) == yaml_path.parent
    first = (yaml_path.parent / "train_8.txt").read_text().splitlines()[0]
    assert (yaml_path.parent / first).exists()


def _load_train_script():
    pytest.importorskip("ultralytics")
    path = PROJECT_ROOT / "scripts" / "02_train_fewshot.py"
    spec = importlib.util.spec_from_file_location("train_fewshot", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_log_no_pierde_minutos_al_saltar(tmp_path):
    mod = _load_train_script()
    log = tmp_path / "log.csv"
    done = {"run": "yolov8_fs_100", "modelo": "YOLOv8", "imagenes": 100, "freeze": 22,
            "epochs": 100, "minutos": 6.05, "status": "completed", "best_pt": "x"}
    mod.update_train_log(log, done)
    mod.update_train_log(log, {**done, "minutos": None, "status": "skipped"})
    df = pd.read_csv(log)
    assert len(df) == 1 and df.loc[0, "minutos"] == 6.05

    mod.update_train_log(log, {**done, "minutos": 7.0})  # reentrenar sí reemplaza
    assert pd.read_csv(log).loc[0, "minutos"] == 7.0
