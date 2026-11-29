from typing import Annotated, Any, cast

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, Field
from pydantic_magic import MagicModel

from smagentic.actions import AnyAction, NextAction, PendingAction, StopAction
from smagentic.context import AppContext, get_app_context
from smagentic.environments import Environment
from smagentic.store import ContainerRecord, status_from_action
from smagentic.task import FinalizedTaskStep, InitialTaskStep, PendingTaskStep, Task
from smagentic.workflows import Workflow
from smagentic.workflows.fsm import UserState

router = APIRouter()

ConfiguredAppContext = Annotated[AppContext, Depends(get_app_context)]


class TaskSummary(BaseModel):
    task_id: str
    workflow_name: str
    status: str
    state_name: str
    parent_task_id: str | None = None


class WorkflowSummary(BaseModel):
    name: str
    description: str


class SubmitTaskArgs(MagicModel):
    task: Task
    overwrite: bool = Field(default=False)


class ReplyArgs(BaseModel):
    transition: str | None = None
    message: str = ""


def _continues_existing_task(existing: Task, new: Task) -> bool:
    """Whether `new` carries on from `existing`'s step: it follows it, or finishes it by hand
    (the pending step, finalized)."""
    if (
        isinstance(existing.step, PendingTaskStep)
        and isinstance(new.step, FinalizedTaskStep)
        and new.step.step_id == existing.step.step_id
    ):
        return True
    parent = new.step.maybe_previous
    while parent:
        if parent.step_id == existing.step.step_id:
            return True
        parent = parent.maybe_previous
    return False


def _workflow_environment(workflow: Workflow, ctx: AppContext) -> Environment | None:
    """The environment a new task's base comes from: that of its first state that names one.
    Every environment in a config shares one host project, so any of them would do."""
    states: dict[str, Any] = getattr(workflow, "states", None) or {}
    initial = getattr(workflow, "initial_state", None)
    ordered = sorted(states.items(), key=lambda item: item[0] != initial)
    for _, state in ordered:
        name = getattr(state, "environment", None)
        if isinstance(name, str) and name in ctx.environments:
            return ctx.environments[name]
    return None


@router.post("/tasks", status_code=201)
async def submit_task(args: SubmitTaskArgs, ctx: ConfiguredAppContext) -> dict[str, str]:
    """Submit a new task, or the continuation of a stored one."""
    task = args.task
    workflow = ctx.workflows.get(task.workflow_name)
    if workflow is None:
        raise HTTPException(status_code=404, detail=f"Unknown workflow {task.workflow_name!r}")
    if existing := await ctx.store.get(task.task_id):
        if isinstance(existing, NextAction):
            # Even with overwrite: its step is in flight and would be recorded over this one.
            detail = f"Task {task.task_id!r} is running"
            if args.overwrite:
                detail += "; cancel it first"
            raise HTTPException(status_code=409, detail=detail)
        if not args.overwrite and not _continues_existing_task(existing.task, task):
            raise HTTPException(status_code=409, detail=f"Task {task.task_id!r} already exists")
    if isinstance(task.step, InitialTaskStep):
        if task.base is None and (environment := _workflow_environment(workflow, ctx)):
            try:
                task.base = await environment.base()
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"No base revision: {exc}") from exc
        if task.step.start is None:
            task.step.start = task.base
        try:
            task = task.with_step(workflow.process_initial_step(task.step))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    if isinstance(task.step, PendingTaskStep):
        await ctx.runner.submit(cast(Task[PendingTaskStep], task))
    elif isinstance(task.step, FinalizedTaskStep):
        # Through the runner, like any stop: released if successful, and its parent wakes.
        await ctx.runner.finish(cast(Task[FinalizedTaskStep], task))
    else:
        raise HTTPException(status_code=422, detail="Cannot handle task")
    return {"task_id": task.task_id}


@router.get("/tasks")
async def list_tasks(ctx: ConfiguredAppContext) -> list[TaskSummary]:
    return [
        TaskSummary(
            task_id=a.task.task_id,
            workflow_name=a.task.workflow_name,
            status=status_from_action(a),
            state_name=a.task.step.state_name,
            parent_task_id=a.task.parent_task_id,
        )
        for a in await ctx.store.list_all()
    ]


async def _get_action(ctx: AppContext, task_id: str) -> AnyAction:
    action = await ctx.store.get(task_id)
    if action is None:
        raise HTTPException(status_code=404, detail=f"Task {task_id!r} not found")
    return cast(AnyAction, action)


@router.get("/tasks/{task_id}", response_class=Response)
async def get_task(task_id: str, ctx: ConfiguredAppContext) -> Response:
    """The task's last action, with its whole step chain."""
    # Dumped by the model itself so every step keeps its subclass and type key.
    action = await _get_action(ctx, task_id)
    return Response(content=action.model_dump_json(), media_type="application/json")


@router.post("/tasks/{task_id}/reply")
async def reply(task_id: str, args: ReplyArgs, ctx: ConfiguredAppContext) -> dict[str, str]:
    """Answer a task waiting at a user state: choose its next state and pass a message."""
    action = await _get_action(ctx, task_id)
    if not isinstance(action, PendingAction):
        status = status_from_action(action)
        raise HTTPException(status_code=409, detail=f"Task {task_id!r} is not pending ({status})")
    workflow = ctx.workflows.get(action.task.workflow_name)
    states: dict[str, Any] = getattr(workflow, "states", None) or {}
    state = states.get(action.task.step.state_name)
    if not isinstance(state, UserState):
        raise HTTPException(
            status_code=409, detail=f"State {action.task.step.state_name!r} is not a user state"
        )
    transition = args.transition
    if transition is None:
        if len(state.transitions) != 1:
            raise HTTPException(
                status_code=400, detail=f"Choose a transition: {', '.join(state.transitions)}"
            )
        transition = state.transitions[0]
    try:
        task = state.apply_user_input(action.task, transition, args.message)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    await ctx.runner.submit(task)
    return {"task_id": task_id}


@router.post("/tasks/{task_id}/cancel")
async def cancel(task_id: str, ctx: ConfiguredAppContext) -> dict[str, str]:
    """Stop a running, queued or waiting task. It keeps its containers (see DELETE nodes)."""
    action = await _get_action(ctx, task_id)
    if isinstance(action, StopAction):
        status = status_from_action(action)
        raise HTTPException(status_code=409, detail=f"Task {task_id!r} is not running ({status})")
    try:
        await ctx.runner.cancel(task_id)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"task_id": task_id}


@router.get("/tasks/{task_id}/nodes")
async def list_nodes(task_id: str, ctx: ConfiguredAppContext) -> list[ContainerRecord]:
    """The containers a task's agent nodes run in."""
    await _get_action(ctx, task_id)
    return await ctx.store.containers(task_id)


@router.delete("/tasks/{task_id}/nodes")
async def release_nodes(task_id: str, ctx: ConfiguredAppContext) -> dict[str, str]:
    """Release a stopped task's containers. A task that failed or was cancelled keeps them."""
    action = await _get_action(ctx, task_id)
    if not isinstance(action, StopAction):
        status = status_from_action(action)
        raise HTTPException(
            status_code=409, detail=f"Task {task_id!r} is {status}; cancel it first"
        )
    await ctx.runner.release(task_id)
    return {"task_id": task_id}


@router.get("/workflows")
async def list_workflows(ctx: ConfiguredAppContext) -> list[WorkflowSummary]:
    return [
        WorkflowSummary(name=w.name, description=w.description)
        for w in sorted(ctx.workflows.values(), key=lambda w: w.name)
    ]


@router.get("/workflows/{workflow_name}")
async def get_workflow(workflow_name: str, ctx: ConfiguredAppContext) -> dict[str, Any]:
    workflow = ctx.workflows.get(workflow_name)
    if workflow is None:
        raise HTTPException(status_code=404, detail=f"Workflow {workflow_name!r} not found")
    return workflow.model_dump()
