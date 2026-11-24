"""
Re-export utilitas evaluasi dan penyimpanan model dari algorithm.utils
"""

import sys
from pathlib import Path

# Memastikan modul src dan algorithm ada di sys.path
SRC_DIR = Path(__file__).resolve().parent.parent
ALGO_DIR = SRC_DIR / "algorithm"
for p in [str(SRC_DIR), str(ALGO_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from algorithm.utils import (
    save_model,
    load_model,
    evaluate_classifier,
    compare_models,
)

__all__ = [
    "save_model",
    "load_model",
    "evaluate_classifier",
    "compare_models",
]
