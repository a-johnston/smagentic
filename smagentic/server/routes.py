from typing import cast

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from smagentic.actions import NextAction, PendingAction, StopAction
from smagentic.runner import Runner
from smagentic.store import TaskStore, status_from_action
from smagentic.task import InitialTaskStep, PendingTaskStep, TaskStep
from smagentic.workflows import Workflow

router = APIRouter()


class TaskSummary(BaseModel):
    task_id: str
    workflow_name: str
    status: str
    step: int


@router.post("/tasks", status_code=201)
async def submit_task(
    step: TaskStep,
    request: Request,
    overwrite: bool = False,
) -> dict[str, str]:
    runner = cast(Runner, request.app.state.runner)
    store = cast(TaskStore, request.app.state.store)
    workflows = cast(dict[str, Workflow], request.app.state.workflows)

    if step.workflow_name not in workflows:
        raise HTTPException(status_code=404, detail=f"Unknown workflow {step.workflow_name!r}")

    if isinstance(step, InitialTaskStep):
        if store.has(step.task_id):
            raise HTTPException(status_code=409, detail=f"Task {step.task_id!r} already exists")
        workflow = workflows[step.workflow_name]
        try:
            pending = workflow.process_initial_step(step)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        store.update(NextAction(task=pending))
        await runner.queue.put(pending)
    elif isinstance(step, PendingTaskStep):
        if not store.has(step.task_id):
            store.update(NextAction(task=step))
        await runner.queue.put(step)

    return {"task_id": step.task_id}


@router.get("/tasks")
async def list_tasks(request: Request) -> list[TaskSummary]:
    store: TaskStore = request.app.state.store
    return [
        TaskSummary(
            task_id=a.task.task_id,
            workflow_name=a.task.workflow_name,
            status=status_from_action(a),
            step=a.task.step,
        )
        for a in store.list_all()
    ]


@router.get("/tasks/{task_id}")
async def get_task(task_id: str, request: Request) -> NextAction | PendingAction | StopAction:
    store = cast(TaskStore, request.app.state.store)
    action = store.get(task_id)
    if action is None:
        raise HTTPException(status_code=404, detail=f"Task {task_id!r} not found")
    return cast(NextAction | PendingAction | StopAction, action)
