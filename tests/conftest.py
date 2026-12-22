import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _repo_root(monkeypatch):
    """Configs use paths relative to the repo root, like the make targets."""
    monkeypatch.chdir(ROOT)
    yield
    os.chdir(ROOT)
