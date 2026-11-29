from pathlib import Path

import pytest

from tests.fakes.environment import FakeEnvironment
from tests.fakes.git import init_repo


@pytest.fixture
def project(tmp_path: Path) -> Path:
    return init_repo(tmp_path / "project")


@pytest.fixture
def fake_env(tmp_path: Path, project: Path) -> FakeEnvironment:
    return FakeEnvironment.model_validate(
        {"name": "work", "project": str(project), "root": str(tmp_path / "containers")}
    )
