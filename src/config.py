"""Central configuration, paths, and constants for Water Quality Prediction."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
DATA_PATH: Path = DATA_DIR / "water_potability.csv"
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"

RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2

FEATURE_COLUMNS: list[str] = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]

TARGET_COLUMN: str = "Potability"
EXPECTED_COLUMNS: list[str] = FEATURE_COLUMNS + [TARGET_COLUMN]

VALID_RANGES: dict[str, tuple[float | None, float | None]] = {
    "ph": (0.0, 14.0),
    "Hardness": (0.0, None),
    "Solids": (0.0, None),
    "Chloramines": (0.0, None),
    "Sulfate": (0.0, None),
    "Conductivity": (0.0, None),
    "Organic_carbon": (0.0, None),
    "Trihalomethanes": (0.0, None),
    "Turbidity": (0.0, None),
}

DISCLAIMER_TEXT: str = (
    "Disclaimer: This is an educational model and NOT a substitute for "
    "official laboratory water testing."
)


def ensure_directories() -> None:
    """Create required output directories if they do not already exist."""
    for directory in (MODELS_DIR, REPORTS_DIR, FIGURES_DIR, NOTEBOOKS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


ensure_directories()
