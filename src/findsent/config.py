from pathlib import Path

ROOT = Path(__file__).parents[2].resolve()
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SEED = 42
LABELS = ["negative", "neutral", "positive"]
