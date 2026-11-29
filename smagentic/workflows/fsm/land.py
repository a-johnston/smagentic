from smagentic.workflows.fsm.states import MethodContext


async def land_latest(ctx: MethodContext) -> str:
    """Land the task's latest produced revision onto the host branch it started from, through
    the state's environment. For use as a MethodState `fn`."""
    revision = ctx.task.latest_produced()
    if revision is None:
        raise ValueError("Nothing to land: no step has produced a revision")
    base = ctx.task.base
    if base is None:
        raise ValueError("Nothing to land onto: the task has no base revision")
    if base.source != "host":
        raise ValueError(
            f"Nothing to land onto: the task started from {base.name!r} in {base.source}, not a"
            " host branch. A child workflow's work goes back to its parent when the parent"
            " resumes; end the child at a terminal state instead of landing it."
        )
    if ctx.environment is None:
        raise ValueError("land_latest needs an environment")
    commit = await ctx.environment.land(revision, onto=base.name)
    return f"Landed {revision.name} onto {base.name} at {commit[:12]}"
