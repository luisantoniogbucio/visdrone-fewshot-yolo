"""Descarga VisDrone2019-DET y los pesos del proyecto.

Ejemplos:
    python scripts/00_download.py --dataset                 # train + val + test-dev (~2.3 GB)
    python scripts/00_download.py --dataset --splits val test
    python scripts/00_download.py --weights base fewshot    # desde el GitHub Release del repo
    python scripts/00_download.py --pack-weights            # prepara dist/weights/ para publicar un Release
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ACTIVE_CLASS_PROFILE, WEIGHTS_RELEASE_TAG, weights_manifest
from src.dataset_utils import (
    RAW_VISDRONE_DIR,
    ULTRALYTICS_VISDRONE_URLS,
    extract_visdrone_zip,
    raw_split_available,
)

DIST_DIR = PROJECT_ROOT / "dist" / "weights"


def _download(url: str, dest: Path, headers: dict | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req) as resp, open(tmp, "wb") as fh:
        total = int(resp.headers.get("Content-Length") or 0)
        done, last_pct = 0, -10
        while chunk := resp.read(1 << 20):
            fh.write(chunk)
            done += len(chunk)
            pct = 100 * done / total if total else 0
            if total and (sys.stdout.isatty() or pct - last_pct >= 10 or done == total):
                end = "" if sys.stdout.isatty() else "\n"
                print(f"\r  {dest.name}: {pct:5.1f}% de {total / 1e6:.0f} MB", end=end, flush=True)
                last_pct = pct
    if sys.stdout.isatty():
        print()
    tmp.replace(dest)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _github_repo() -> str:
    """owner/repo a partir del remoto `origin` (o de la variable VISDRONE_REPO)."""
    if os.environ.get("VISDRONE_REPO"):
        return os.environ["VISDRONE_REPO"]
    url = subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), "remote", "get-url", "origin"], capture_output=True, text=True, check=True
    ).stdout.strip()
    tail = url.split("github.com", 1)[1].lstrip(":/")
    return tail.removesuffix(".git")


def download_dataset(splits: list[str]) -> None:
    for split in splits:
        if raw_split_available(split):
            print(f"[OK] {split} ya existe en {RAW_VISDRONE_DIR}")
            continue
        url = ULTRALYTICS_VISDRONE_URLS[split]
        zip_path = RAW_VISDRONE_DIR / Path(url).name
        print(f"Descargando {split}: {url}")
        _download(url, zip_path)
        extract_visdrone_zip(zip_path, RAW_VISDRONE_DIR, remove_zip=True)
        if not raw_split_available(split):
            raise RuntimeError(f"El zip de {split} no tiene la estructura esperada (images/ y annotations/)")


def _fetch_release_asset(repo: str, tag: str, asset: str, dest: Path) -> None:
    url = f"https://github.com/{repo}/releases/download/{tag}/{asset}"
    token = os.environ.get("GITHUB_TOKEN")
    try:
        _download(url, dest, {"Authorization": f"Bearer {token}"} if token else None)
        return
    except Exception as exc:  # repos privados: probar con el CLI de GitHub
        if shutil.which("gh") is None:
            raise RuntimeError(
                f"No se pudo descargar {url} ({exc}). Si el repo es privado instala `gh` y haz `gh auth login`."
            ) from exc
    dest.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["gh", "release", "download", tag, "-R", repo, "-p", asset, "-O", str(dest), "--clobber"],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"No se encontró '{asset}' en el Release '{tag}' de {repo}: {proc.stderr.strip()}\n"
            "¿Ya se publicaron los pesos? Ver 'Publicar los pesos' en el README."
        )


def download_weights(groups: list[str], tag: str) -> None:
    manifest = weights_manifest(ACTIVE_CLASS_PROFILE)
    repo = _github_repo()
    sums_path = DIST_DIR.parent / f"SHA256SUMS_{tag}.json"
    try:
        _fetch_release_asset(repo, tag, "SHA256SUMS.json", sums_path)
        sums = json.loads(sums_path.read_text(encoding="utf-8"))
    except RuntimeError:
        print("[AVISO] El Release no tiene SHA256SUMS.json; no se verificará la integridad.")
        sums = {}

    for group in groups:
        for asset, dest in manifest[group].items():
            if not dest.exists():
                print(f"Descargando {asset} -> {dest.relative_to(PROJECT_ROOT)}")
                _fetch_release_asset(repo, tag, asset, dest)
            if asset in sums and _sha256(dest) != sums[asset]:
                raise RuntimeError(f"SHA-256 distinto en {dest}; bórralo y vuelve a descargar.")
            print(f"[OK] {dest.relative_to(PROJECT_ROOT)}")


def pack_weights(tag: str) -> None:
    """Copia los pesos locales a dist/weights/ con el nombre de asset y escribe sus SHA-256."""
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    sums = {}
    for group in weights_manifest(ACTIVE_CLASS_PROFILE).values():
        for asset, src in group.items():
            if not src.exists():
                print(f"[FALTA] {src.relative_to(PROJECT_ROOT)}")
                continue
            shutil.copy2(src, DIST_DIR / asset)
            sums[asset] = _sha256(src)
    (DIST_DIR / "SHA256SUMS.json").write_text(json.dumps(sums, indent=2), encoding="utf-8")
    print(f"\n{len(sums)} archivos en {DIST_DIR.relative_to(PROJECT_ROOT)}. Publícalos con:\n")
    print(f'  gh release create {tag} dist/weights/* --title "Pesos del proyecto" --notes "Pesos base y few-shot"')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", action="store_true", help="Descargar VisDrone2019-DET")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"], choices=list(ULTRALYTICS_VISDRONE_URLS))
    parser.add_argument("--weights", nargs="+", choices=["base", "fewshot"], help="Descargar pesos del Release")
    parser.add_argument("--pack-weights", action="store_true", help="Preparar dist/weights/ para publicar")
    parser.add_argument("--tag", default=WEIGHTS_RELEASE_TAG)
    args = parser.parse_args()

    if not (args.dataset or args.weights or args.pack_weights):
        parser.print_help()
        return
    if args.dataset:
        download_dataset(args.splits)
    if args.weights:
        download_weights(args.weights, args.tag)
    if args.pack_weights:
        pack_weights(args.tag)


if __name__ == "__main__":
    main()
