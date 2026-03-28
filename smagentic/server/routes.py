from fastapi import APIRouter, HTTPException, Request

from smagentic.runner import Runner
from smagentic.task import InitialTaskStep, PendingTaskStep, TaskStep
from smagentic.workflows import Workflow

from .app import TaskRegistry

router = APIRouter()


@router.post("/tasks", status_code=201)
async def submit_task(step: TaskStep, request: Request) -> dict[str, str]:
    runner: Runner = request.app.state.runner
    registry: TaskRegistry = request.app.state.registry
    workflows: dict[str, Workflow] = request.app.state.workflows

    if step.workflow_name not in workflows:
        raise HTTPException(status_code=404, detail=f"Unknown workflow {step.workflow_name!r}")

    if isinstance(step, InitialTaskStep):
        if registry.has(step.task_id):
            raise HTTPException(status_code=409, detail=f"Task {step.task_id!r} already exists")
        workflow = workflows[step.workflow_name]
        try:
            pending = workflow.process_initial_step(step)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        registry.register(step.task_id, step.workflow_name, step.step)
        await runner.queue.put(pending)
    elif isinstance(step, PendingTaskStep):
        if not registry.has(step.task_id):
            registry.register(step.task_id, step.workflow_name, step.step)
        await runner.queue.put(step)

    return {"task_id": step.task_id}
