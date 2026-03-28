from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from smagentic.actions import TaskResult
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


@router.get("/tasks")
async def list_tasks(request: Request) -> list[dict]:
    registry: TaskRegistry = request.app.state.registry
    return [
        {
            "task_id": e["task_id"],
            "workflow_name": e["workflow_name"],
            "status": e["status"],
            "step": e["step"],
        }
        for e in registry.list_all()
    ]


@router.get("/tasks/{task_id}")
async def get_task(task_id: str, request: Request) -> JSONResponse:
    registry: TaskRegistry = request.app.state.registry
    entry = registry.get(task_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Task {task_id!r} not found")

    body: dict = {
        "task_id": entry["task_id"],
        "workflow_name": entry["workflow_name"],
        "status": entry["status"],
        "step": entry["step"],
    }

    result: TaskResult | None = entry["result"]
    if result is not None:
        if entry["status"] in ("success", "error"):
            body["result"] = result.model_dump(mode="json")
        elif entry["status"] == "pending_input":
            body["result"] = result.model_dump(mode="json")
            body["pending_action"] = result.last_action.model_dump(mode="json")

    return JSONResponse(content=body)
