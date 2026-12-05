"""Test isolation for the Multimodal Social Semiotics module (issue #436).

The pipeline's default storage is MongoDB with SQLite fallback and CSV export.
The test suite must not touch any real database or write into the repository,
so storage is disabled for every test and the output directory is redirected to
a temporary location. Tests that exercise the storage layer itself override
these variables explicitly.
"""

from __future__ import annotations

import os

import pytest


@pytest.fixture(autouse=True, scope="session")
def _isolate_social_semiotics_storage(tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("social_semiotics_out")
    os.environ.setdefault("LACLAUGPT_SOCIAL_SEMIOTICS_STORAGE", "none")
    os.environ.setdefault("LACLAUGPT_SOCIAL_SEMIOTICS_OUT", str(out_dir))
    os.environ.setdefault("LACLAUGPT_SOCIAL_SEMIOTICS_SQLITE", str(out_dir / "test.sqlite3"))
    yield
