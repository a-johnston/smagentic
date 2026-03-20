from smagentic.magic import MagicModel
from smagentic.queue import StateQueue
from smagentic.runner import Runner


class Config(MagicModel):
    runner: Runner
    queue: StateQueue
