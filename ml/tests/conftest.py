from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from neuroseg.data.lgg import build_index
from neuroseg.data.synthetic import generate_synthetic_dataset


@pytest.fixture(scope="session")
def synth_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("synth")
    return generate_synthetic_dataset(out, n_patients=8, n_slices=10, size=64, seed=1)


@pytest.fixture(scope="session")
def synth_index(synth_root: Path) -> pd.DataFrame:
    return build_index(synth_root, cache=False)
