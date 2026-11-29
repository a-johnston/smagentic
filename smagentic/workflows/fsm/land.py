from smagentic.workflows.fsm.states import MethodContext


async def land_latest(ctx: MethodContext) -> str:
    """Land the task's latest produced revision onto its base branch (as named on the host)
    through the state's environment. For use as a MethodState `fn`."""
    revision = ctx.task.latest_produced()
    if revision is None:
        raise ValueError("Nothing to land: no step has produced a revision")
    base = ctx.task.base
    if base is None:
        raise ValueError("Nothing to land onto: the task has no base revision")
    if ctx.environment is None:
        raise ValueError("land_latest needs an environment")
    onto = base.host or base.name
    commit = await ctx.environment.land(revision, onto=onto)
    return f"Landed {revision.name} onto {onto} at {commit[:12]}"
