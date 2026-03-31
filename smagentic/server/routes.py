from dataclasses import dataclass
from typing import Annotated, Any, cast

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from smagentic.actions import AnyAction, NextAction, StopAction
from smagentic.magic import MagicModel
from smagentic.runner import Runner
from smagentic.store import TaskStore, status_from_action
from smagentic.task import FinalizedTaskStep, InitialTaskStep, PendingTaskStep, TaskStep
from smagentic.workflows import Workflow

router = APIRouter()


@dataclass
class AppState:
    runner: Runner
    store: TaskStore
    workflows: dict[str, Workflow]

    def set_for_app(self, app: FastAPI) -> None:
        app.state.app_state = self


def _get_app_state(request: Request) -> AppState:
    if (state := request.app.state.app_state) and isinstance(state, AppState):
        return state
    raise ValueError("state.app_state is not AppState")


ConfiguredAppState = Annotated[AppState, Depends(_get_app_state)]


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
    state: ConfiguredAppState,
) -> dict[str, str]:
    task = args.task
    if task.workflow_name not in state.workflows:
        raise HTTPException(status_code=404, detail=f"Unknown workflow {task.workflow_name!r}")
    if (
        (existing := await state.store.get(task.task_id))
        and not _continues_existing_task(existing.task, task)
        and not args.overwrite
    ):
        raise HTTPException(status_code=409, detail=f"Task {task.task_id!r} already exists")
    if isinstance(task, InitialTaskStep):
        workflow = state.workflows[task.workflow_name]
        try:
            task = workflow.process_initial_step(task)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    if isinstance(task, PendingTaskStep):
        await state.store.update(NextAction(task=task))
        await state.runner.queue.put(task)
    elif isinstance(task, FinalizedTaskStep):
        await state.store.update(StopAction(task=task))
    else:
        raise HTTPException(status_code=422, detail=f"Cannot handle step {task}")

    return {"task_id": task.task_id}


@router.get("/tasks")
async def list_tasks(state: ConfiguredAppState) -> list[TaskSummary]:
    return [
        TaskSummary(
            task_id=a.task.task_id,
            workflow_name=a.task.workflow_name,
            status=status_from_action(a),
            step=a.task.step,
        )
        for a in await state.store.list_all()
    ]


@router.get("/tasks/{task_id}")
async def get_task(task_id: str, state: ConfiguredAppState) -> AnyAction:
    # Return type as union rather than base type to avoid type discriminator key from being omitted.
    action = await state.store.get(task_id)
    if action is None:
        raise HTTPException(status_code=404, detail=f"Task {task_id!r} not found")
    return cast(AnyAction, action)


@router.get("/workflows")
async def list_workflows(state: ConfiguredAppState) -> list[WorkflowSummary]:
    return [
        WorkflowSummary(name=w.name, description=w.description)
        for w in sorted(state.workflows.values())
    ]


@router.get("/workflows/{workflow_name}")
async def get_workflow(workflow_name: str, state: ConfiguredAppState) -> dict[str, Any]:
    workflow = state.workflows.get(workflow_name)
    if workflow is None:
        raise HTTPException(status_code=404, detail=f"Workflow {workflow_name!r} not found")
    return workflow.model_dump()
