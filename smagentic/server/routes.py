from typing import Annotated, Any, cast

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from smagentic.actions import AnyAction, NextAction, StopAction
from smagentic.context import AppContext, get_app_context
from smagentic.magic import MagicModel
from smagentic.permissions import PermissionResponse
from smagentic.store import status_from_action
from smagentic.task import FinalizedTaskStep, InitialTaskStep, PendingTaskStep, Task

router = APIRouter()

ConfiguredAppContext = Annotated[AppContext, Depends(get_app_context)]


class TaskSummary(BaseModel):
    task_id: str
    workflow_name: str
    status: str


class WorkflowSummary(BaseModel):
    name: str
    description: str


class SubmitTaskArgs(MagicModel):
    task: Task
    overwrite: bool = Field(default=False)


def _continues_existing_task(existing: Task, new: Task) -> bool:
    parent = new.step.maybe_previous
    while parent:
        if parent.step_id == existing.step.step_id:
            return True
        parent = parent.maybe_previous
    return False


@router.post("/tasks", status_code=201)
async def submit_task(
    args: SubmitTaskArgs,
    ctx: ConfiguredAppContext,
) -> dict[str, str]:
    task = args.task
    if task.workflow_name not in ctx.workflows:
        raise HTTPException(status_code=404, detail=f"Unknown workflow {task.workflow_name!r}")
    if (
        (existing := await ctx.store.get(task.task_id))
        and not _continues_existing_task(existing.task, task)
        and not args.overwrite
    ):
        raise HTTPException(status_code=409, detail=f"Task {task.task_id!r} already exists")
    if isinstance(task.step, InitialTaskStep):
        workflow = ctx.workflows[task.workflow_name]
        try:
            task = task.with_step(workflow.process_initial_step(task.step))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    if isinstance(task.step, PendingTaskStep):
        await ctx.store.update(NextAction(task=cast(Task[PendingTaskStep], task)))
        await ctx.runner.submit(cast(Task[PendingTaskStep], task))
    elif isinstance(task.step, FinalizedTaskStep):
        await ctx.store.update(StopAction(task=cast(Task[FinalizedTaskStep], task)))
    else:
        raise HTTPException(status_code=422, detail="Cannot handle task")

    return {"task_id": task.task_id}


@router.get("/tasks")
async def list_tasks(ctx: ConfiguredAppContext) -> list[TaskSummary]:
    if ctx.store is None:
        return []
    return [
        TaskSummary(
            task_id=a.task.task_id,
            workflow_name=a.task.workflow_name,
            status=status_from_action(a),
        )
        for a in await ctx.store.list_all()
    ]


@router.get("/tasks/{task_id}")
async def get_task(task_id: str, ctx: ConfiguredAppContext) -> AnyAction:
    # Return type as union rather than base type to avoid type discriminator key from being omitted.
    if ctx.store is None:
        raise HTTPException(status_code=500, detail="No store configured")
    action = await ctx.store.get(task_id)
    if action is None:
        raise HTTPException(status_code=404, detail=f"Task {task_id!r} not found")
    return cast(AnyAction, action)


@router.get("/workflows")
async def list_workflows(ctx: ConfiguredAppContext) -> list[WorkflowSummary]:
    return [
        WorkflowSummary(name=w.name, description=w.description)
        for w in sorted(ctx.workflows.values())
    ]


@router.get("/workflows/{workflow_name}")
async def get_workflow(workflow_name: str, ctx: ConfiguredAppContext) -> dict[str, Any]:
    workflow = ctx.workflows.get(workflow_name)
    if workflow is None:
        raise HTTPException(status_code=404, detail=f"Workflow {workflow_name!r} not found")
    return workflow.model_dump()


class PermissionSummary(BaseModel):
    tool_call_id: str
    title: str
    permission: dict[str, Any]
    role: str


@router.get("/permissions")
async def list_permissions(ctx: ConfiguredAppContext) -> list[PermissionSummary]:
    return [
        PermissionSummary(
            tool_call_id=p.tool_call_id,
            title=p.request.title,
            permission=p.request.permission.model_dump(),
            role=p.role,
        )
        for p in ctx.pending_permissions.values()
    ]


@router.post("/permissions/{tool_call_id}")
async def resolve_permission(
    tool_call_id: str,
    args: PermissionResponse,
    ctx: ConfiguredAppContext,
) -> dict[str, str]:
    prompt = ctx.pending_permissions.get(tool_call_id)
    if prompt is None:
        raise HTTPException(status_code=404, detail="Permission request not found")
    if prompt._future is None:
        raise HTTPException(status_code=500, detail="No future on permission prompt")
    prompt._future.set_result(args)
    return {"status": "resolved"}
