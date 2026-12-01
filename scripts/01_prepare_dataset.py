from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ACTIVE_CLASS_PROFILE, CLASS_PROFILES, FEWSHOT_SIZES, RANDOM_SEED
from src.dataset_utils import build_profile_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", type=str, default=ACTIVE_CLASS_PROFILE, choices=list(CLASS_PROFILES.keys()))
    parser.add_argument("--sizes", type=int, nargs="+", default=FEWSHOT_SIZES)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    summary = build_profile_dataset(profile_name=args.profile, sizes=args.sizes, seed=args.seed)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
