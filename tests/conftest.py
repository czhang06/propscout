import os
from pathlib import Path

# The fits here are tiny. With one thread per core, LightGBM and scikit-learn spend most of the
# time making threads wait for each other. Must be set before numpy loads. LOKY_MAX_CPU_COUNT is
# what LightGBM's n_jobs=-1 resolves through.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
    os.environ.setdefault(_var, "2")

import pytest  # noqa: E402

from propscout import db  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def con():
    c = db.connect(":memory:")
    yield c
    c.close()


@pytest.fixture
def pdf_2022():
    return (FIXTURES / "injury_2022-01-10_05PM.pdf").read_bytes()


@pytest.fixture
def pdf_2026():
    return (FIXTURES / "injury_2026-11-25_05_00PM.pdf").read_bytes()
