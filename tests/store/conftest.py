import pytest

from smagentic.store import MemoryTaskStore, SqliteTaskStore


@pytest.fixture(params=["memory", "sqlite"])
async def store(request, tmp_path):
    if request.param == "memory":
        yield MemoryTaskStore()
    else:
        async with SqliteTaskStore(tmp_path / "test.db") as s:
            yield s
