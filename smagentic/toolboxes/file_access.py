from pathlib import Path

from smagentic.tool import tool
from smagentic.toolboxes.toolbox import CommonToolbox


@tool
def read_file_text(path: str) -> str:
    return Path(path).read_text()


file_access = CommonToolbox(tools=[])
