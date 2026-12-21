"""Shared fixtures. Tests import repo modules by path, not by installed package."""
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


@pytest.fixture
def repo_root():
    return REPO_ROOT


@pytest.fixture
def model_dataset():
    return pd.read_excel(REPO_ROOT / "data" / "model_dataset_2021_2022.xlsx",
                         sheet_name="model_data")
