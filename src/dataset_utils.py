from __future__ import annotations

import json
import os
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import yaml
from PIL import Image, UnidentifiedImageError

from src.config import (
    ACTIVE_CLASS_PROFILE,
    CLASS_PROFILES,
    DATA_DIR,
    DATASETS_ROOT,
    FEWSHOT_SIZES,
    RANDOM_SEED,
    get_data_yaml,
)

ULTRALYTICS_VISDRONE_URLS: Dict[str, str] = {
    "train": "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-train.zip",
    "val": "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip",
    "test": "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-test-dev.zip",
}

RAW_VISDRONE_DIR = DATA_DIR / "VisDrone_raw"
RAW_SPLIT_FOLDERS: Dict[str, str] = {
    "train": "VisDrone2019-DET-train",
    "val": "VisDrone2019-DET-val",
    "test": "VisDrone2019-DET-test-dev",
}


def get_profile_dataset_dir(profile_name: str = ACTIVE_CLASS_PROFILE) -> Path:
    return DATASETS_ROOT / profile_name


def raw_split_available(split: str, raw_dir: Path = RAW_VISDRONE_DIR) -> bool:
    source_dir = raw_dir / RAW_SPLIT_FOLDERS[split]
    return (source_dir / "images").exists() and (source_dir / "annotations").exists()


def _write_data_yaml(profile_name: str, size, train_txt: str, has_test: bool) -> Path:
    """YAML de Ultralytics SIN clave `path`: la raíz del dataset es la carpeta del propio YAML."""
    cfg = {"train": train_txt, "val": "val.txt"}
    if has_test:
        cfg["test"] = "test.txt"
    cfg["names"] = CLASS_PROFILES[profile_name]["names"]
    yaml_path = get_data_yaml(profile_name, size)
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return yaml_path


def _write_image_list(txt_path: Path, rel_paths: Iterable[str]) -> None:
    # Ultralytics resuelve las rutas que empiezan con "./" respecto a la carpeta del .txt
    txt_path.write_text("".join(f"./{p}\n" for p in rel_paths), encoding="utf-8")


def extract_visdrone_zip(zip_path: Path, dest_dir: Path = RAW_VISDRONE_DIR, remove_zip: bool = False) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)
    if remove_zip and zip_path.exists():
        zip_path.unlink()
    return dest_dir


def _ensure_symlink(link_path: Path, target_path: Path) -> None:
    link_path.parent.mkdir(parents=True, exist_ok=True)
    rel_target = Path(os.path.relpath(target_path, start=link_path.parent))
    if link_path.is_symlink():
        if Path(os.readlink(link_path)) == rel_target:
            return
        link_path.unlink()
    elif link_path.exists():
        raise FileExistsError(f"Ya existe {link_path} y no es symlink")
    link_path.symlink_to(rel_target)


def convert_split_to_yolo(
    split: str,
    profile_name: str = ACTIVE_CLASS_PROFILE,
    raw_dir: Path = RAW_VISDRONE_DIR,
    min_box_px: float = 2.0,
) -> Tuple[pd.DataFrame, Dict]:
    if profile_name not in CLASS_PROFILES:
        raise ValueError(f"Perfil no válido: {profile_name}")

    profile = CLASS_PROFILES[profile_name]
    raw_to_target: Dict[int, int] = profile["raw_to_target"]
    target_names: Dict[int, str] = profile["names"]

    source_dir = raw_dir / RAW_SPLIT_FOLDERS[split]
    src_images_dir = source_dir / "images"
    src_ann_dir = source_dir / "annotations"

    if not src_images_dir.exists() or not src_ann_dir.exists():
        raise FileNotFoundError(f"No existe {source_dir}")

    dataset_dir = get_profile_dataset_dir(profile_name)
    dst_images_dir = dataset_dir / "images" / split
    dst_labels_dir = dataset_dir / "labels" / split
    dst_labels_dir.mkdir(parents=True, exist_ok=True)
    _ensure_symlink(dst_images_dir, src_images_dir)

    records: List[Dict] = []
    cleaning_stats = {
        "split": split,
        "profile": profile_name,
        "total_images_seen": 0,
        "corrupt_images_skipped": 0,
        "raw_boxes_total": 0,
        "ignored_score0_boxes": 0,
        "other_class_boxes": 0,
        "degenerate_boxes_dropped": 0,
        "clamped_boxes": 0,
        "valid_target_boxes": 0,
    }

    for img_path in sorted(src_images_dir.glob("*.jpg")):
        cleaning_stats["total_images_seen"] += 1
        try:
            with Image.open(img_path) as im:
                img_w, img_h = im.size
        except (UnidentifiedImageError, OSError):
            cleaning_stats["corrupt_images_skipped"] += 1
            continue

        ann_path = src_ann_dir / f"{img_path.stem}.txt"
        yolo_lines: List[str] = []
        class_counts: Dict[int, int] = {cid: 0 for cid in target_names}
        box_areas_px: List[float] = []
        box_min_sides_px: List[float] = []
        box_rel_areas: List[float] = []
        n_occluded = 0
        n_truncated = 0

        if ann_path.exists():
            for raw_line in ann_path.read_text(encoding="utf-8").strip().splitlines():
                if not raw_line.strip():
                    continue
                parts = [p.strip() for p in raw_line.split(",") if p.strip() != ""]
                if len(parts) < 6:
                    continue
                cleaning_stats["raw_boxes_total"] += 1

                x, y, w, h = map(float, parts[:4])
                score = int(parts[4])
                raw_cls = int(parts[5])
                trunc = int(parts[6]) if len(parts) > 6 else 0
                occl = int(parts[7]) if len(parts) > 7 else 0

                # En VisDrone score == 0 indica regiones ignoradas
                if score == 0:
                    cleaning_stats["ignored_score0_boxes"] += 1
                    continue

                if raw_cls not in raw_to_target:
                    cleaning_stats["other_class_boxes"] += 1
                    continue

                x1, y1, x2, y2 = x, y, x + w, y + h
                cx1 = max(0.0, min(float(img_w), x1))
                cy1 = max(0.0, min(float(img_h), y1))
                cx2 = max(0.0, min(float(img_w), x2))
                cy2 = max(0.0, min(float(img_h), y2))

                if (cx1, cy1, cx2, cy2) != (x1, y1, x2, y2):
                    cleaning_stats["clamped_boxes"] += 1

                cw, ch = cx2 - cx1, cy2 - cy1
                if cw < min_box_px or ch < min_box_px:
                    cleaning_stats["degenerate_boxes_dropped"] += 1
                    continue

                xc = ((cx1 + cx2) / 2.0) / img_w
                yc = ((cy1 + cy2) / 2.0) / img_h
                wn = cw / img_w
                hn = ch / img_h

                target_cls = raw_to_target[raw_cls]
                yolo_lines.append(f"{target_cls} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}\n")
                class_counts[target_cls] += 1
                cleaning_stats["valid_target_boxes"] += 1
                box_areas_px.append(cw * ch)
                box_min_sides_px.append(min(cw, ch))
                box_rel_areas.append(wn * hn)
                if occl > 0:
                    n_occluded += 1
                if trunc > 0:
                    n_truncated += 1

        (dst_labels_dir / f"{img_path.stem}.txt").write_text("".join(yolo_lines), encoding="utf-8")

        rec = {
            "filename": img_path.name,
            "rel_image_path": f"images/{split}/{img_path.name}",
            "width": img_w,
            "height": img_h,
            "n_boxes": len(yolo_lines),
            "n_occluded": n_occluded,
            "n_truncated": n_truncated,
            "mean_box_area_px": float(np.mean(box_areas_px)) if box_areas_px else 0.0,
            "median_box_area_px": float(np.median(box_areas_px)) if box_areas_px else 0.0,
            "min_box_side_px": float(np.min(box_min_sides_px)) if box_min_sides_px else 0.0,
            "mean_rel_area": float(np.mean(box_rel_areas)) if box_rel_areas else 0.0,
        }
        for cid, cname in target_names.items():
            rec[f"cls_{cid}_{cname}"] = class_counts[cid]
        records.append(rec)

    df = pd.DataFrame(records)
    stats_dir = dataset_dir / "stats"
    stats_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(stats_dir / f"{split}_metadata.csv", index=False)

    cleaning_stats["images_with_target"] = int((df["n_boxes"] > 0).sum())
    cleaning_stats["images_background_only"] = int((df["n_boxes"] == 0).sum())
    return df, cleaning_stats


def _assign_stratification_bin(df: pd.DataFrame, target_names: Dict[int, str]) -> pd.Series:
    if len(target_names) == 1:
        # labels=False + duplicates="drop": si hay cuantiles repetidos se forman menos de 4 bins
        # sin lanzar "Bin labels must be one fewer than the number of bin edges".
        bins = pd.qcut(df["n_boxes"], q=4, labels=False, duplicates="drop")
        names = ["q1_baja", "q2_media", "q3_alta", "q4_muy_alta"]
        n_bins = int(bins.max()) + 1
        if n_bins < len(names):
            names = [f"q{i + 1}" for i in range(n_bins)]
        return bins.map(lambda b: names[int(b)]).astype(str)

    cls_cols = [f"cls_{cid}_{cname}" for cid, cname in target_names.items()]
    if len(target_names) == 2:
        c0, c1 = cls_cols[0], cls_cols[1]
        both = (df[c0] > 0) & (df[c1] > 0)
        med_total = df.loc[both, "n_boxes"].median() if both.any() else df["n_boxes"].median()
        out = pd.Series("ambas_baja", index=df.index, dtype=str)
        out[(df[c0] > 0) & (df[c1] == 0)] = "solo_" + target_names[0]
        out[(df[c0] == 0) & (df[c1] > 0)] = "solo_" + target_names[1]
        out[both & (df["n_boxes"] > med_total)] = "ambas_alta"
        return out

    rarest_order = list(df[cls_cols].sum().sort_values(ascending=True).index)

    def pick_rarest(row: pd.Series) -> str:
        for col in rarest_order:
            if row[col] > 0:
                return col
        return "empty"

    return df.apply(pick_rarest, axis=1)


def create_nested_fewshot_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    sizes: Iterable[int] = FEWSHOT_SIZES,
    test_df: pd.DataFrame | None = None,
    profile_name: str = ACTIVE_CLASS_PROFILE,
    seed: int = RANDOM_SEED,
    require_positive_in_train: bool = True,
) -> Dict[int, pd.DataFrame]:
    sorted_sizes = sorted(sizes)
    profile = CLASS_PROFILES[profile_name]
    target_names: Dict[int, str] = profile["names"]
    dataset_dir = get_profile_dataset_dir(profile_name)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    pool = train_df[train_df["n_boxes"] > 0].copy() if require_positive_in_train else train_df.copy()
    if len(pool) < sorted_sizes[-1]:
        raise ValueError(f"Solo hay {len(pool)} imágenes disponibles para {sorted_sizes[-1]}")

    pool["stratum"] = _assign_stratification_bin(pool, target_names)
    rng = np.random.default_rng(seed)

    strata_queues: Dict[str, List[int]] = {}
    for stratum, grp in pool.groupby("stratum", sort=True):
        idxs = grp.index.to_numpy().copy()
        rng.shuffle(idxs)
        strata_queues[str(stratum)] = idxs.tolist()

    strata_keys = sorted(strata_queues.keys())
    selected_indices: List[int] = []
    max_n = sorted_sizes[-1]

    while len(selected_indices) < max_n:
        progressed = False
        for sk in strata_keys:
            if strata_queues[sk] and len(selected_indices) < max_n:
                selected_indices.append(strata_queues[sk].pop())
                progressed = True
        if not progressed:
            break

    _write_image_list(dataset_dir / "val.txt", val_df["rel_image_path"])
    has_test = test_df is not None
    if has_test:
        _write_image_list(dataset_dir / "test.txt", test_df["rel_image_path"])

    subsets: Dict[int, pd.DataFrame] = {}
    for n in sorted_sizes:
        sub_df = pool.loc[selected_indices[:n]].copy()
        subsets[n] = sub_df

        _write_image_list(dataset_dir / f"train_{n}.txt", sub_df["rel_image_path"])
        _write_data_yaml(profile_name, n, f"train_{n}.txt", has_test)

    _write_image_list(dataset_dir / "train_full.txt", pool["rel_image_path"])
    _write_data_yaml(profile_name, "full", "train_full.txt", has_test)

    return subsets


def build_profile_dataset(
    profile_name: str = ACTIVE_CLASS_PROFILE,
    sizes: Iterable[int] = FEWSHOT_SIZES,
    seed: int = RANDOM_SEED,
) -> Dict:
    train_df, train_clean = convert_split_to_yolo("train", profile_name=profile_name)
    val_df, val_clean = convert_split_to_yolo("val", profile_name=profile_name)
    test_df, test_clean = None, None
    if raw_split_available("test"):
        test_df, test_clean = convert_split_to_yolo("test", profile_name=profile_name)
    subsets = create_nested_fewshot_splits(
        train_df, val_df, sizes=sizes, test_df=test_df, profile_name=profile_name, seed=seed
    )

    summary = {
        "profile": profile_name,
        "names": CLASS_PROFILES[profile_name]["names"],
        "seed": seed,
        "train_cleaning": train_clean,
        "val_cleaning": val_clean,
        "test_cleaning": test_clean,
        "fewshot_subsets": {},
    }
    for n, sdf in subsets.items():
        per_class = {
            cname: int(sdf[f"cls_{cid}_{cname}"].sum())
            for cid, cname in CLASS_PROFILES[profile_name]["names"].items()
        }
        summary["fewshot_subsets"][str(n)] = {
            "n_images": int(len(sdf)),
            "total_boxes": int(sdf["n_boxes"].sum()),
            "boxes_per_class": per_class,
            "mean_boxes_per_img": round(float(sdf["n_boxes"].mean()), 2),
            "median_boxes_per_img": round(float(sdf["n_boxes"].median()), 2),
            "median_box_area_px": round(float(sdf["median_box_area_px"].median()), 1),
            "strata_distribution": sdf["stratum"].value_counts().sort_index().to_dict(),
        }

    stats_dir = get_profile_dataset_dir(profile_name) / "stats"
    (stats_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary
