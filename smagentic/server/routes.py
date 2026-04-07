from typing import Annotated, Any, cast

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from smagentic.actions import AnyAction, NextAction, StopAction
from smagentic.context import AppContext, require_app_context
from smagentic.magic import MagicModel
from smagentic.permissions import PermissionResponse
from smagentic.store import status_from_action
from smagentic.task import FinalizedTaskStep, InitialTaskStep, PendingTaskStep, TaskStep

router = APIRouter()

ConfiguredAppContext = Annotated[AppContext, Depends(require_app_context)]


class TaskSummary(BaseModel):
    task_id: str
    workflow_name: str
    status: str
    step: int


class WorkflowSummary(BaseModel):
    name: str
    description: str


class SubmitTaskArgs(MagicModel):
    task: TaskStep
    overwrite: bool = Field(default=False)


def _continues_existing_task(existing: TaskStep, new: TaskStep) -> bool:
    parent = new.maybe_previous
    while parent:
        if parent.step_id == existing.step_id:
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
    if ctx.store is None:
        raise HTTPException(status_code=500, detail="No store configured")
    if (
        (existing := await ctx.store.get(task.task_id))
        and not _continues_existing_task(existing.task, task)
        and not args.overwrite
    ):
        raise HTTPException(status_code=409, detail=f"Task {task.task_id!r} already exists")
    if isinstance(task, InitialTaskStep):
        workflow = ctx.workflows[task.workflow_name]
        try:
            task = workflow.process_initial_step(task)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    if isinstance(task, PendingTaskStep):
        await ctx.store.update(NextAction(task=task))
        await ctx.runner.submit(task)
    elif isinstance(task, FinalizedTaskStep):
        await ctx.store.update(StopAction(task=task))
    else:
        raise HTTPException(status_code=422, detail=f"Cannot handle step {task}")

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
            step=a.task.step,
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
    task_id: str


class ResolvePermissionArgs(BaseModel):
    allowed: bool
    persist: bool = False


@router.get("/permissions")
async def list_permissions(ctx: ConfiguredAppContext) -> list[PermissionSummary]:
    return [
        PermissionSummary(
            tool_call_id=p.tool_call_id,
            title=p.title,
            permission=p.permission.model_dump(),
            role=p.role,
            task_id=p.task.task_id,
        )
        for p in ctx.pending_permissions.values()
    ]


@router.post("/permissions/{tool_call_id}")
async def resolve_permission(
    tool_call_id: str,
    args: ResolvePermissionArgs,
    ctx: ConfiguredAppContext,
) -> dict[str, str]:
    prompt = ctx.pending_permissions.get(tool_call_id)
    if prompt is None:
        raise HTTPException(status_code=404, detail="Permission request not found")
    if prompt.future is None:
        raise HTTPException(status_code=500, detail="No future on permission prompt")
    response = PermissionResponse(
        permission=prompt.permission,
        allowed=args.allowed,
        persist=args.persist,
    )
    prompt.future.set_result(response)
    return {"status": "resolved"}
