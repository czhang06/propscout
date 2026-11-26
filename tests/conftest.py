from pathlib import Path

import pytest

from propscout import db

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
