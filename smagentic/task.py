from collections.abc import Callable
from typing import Any, Literal, Self, cast

from pydantic import BaseModel, Field

from smagentic.magic import MagicModel
from smagentic.permissions import LabeledPermission, Permissions
from smagentic.util import format_exc, get_fqn, uuid_str

_MODEL_CONTEXT_KEY = "__smagentic_models__"
_PERMISSIONS_KEY = "__smagentic_permissions__"


class SpawnResult(BaseModel):
    workflow_name: str
    status: str
    last_message: str


class TaskStep(MagicModel, abstract=True):
    state_name: str
    step_id: str = Field(default_factory=uuid_str)
    spawned_task_ids: list[str] = Field(default_factory=list)
    maybe_previous: FinalizedTaskStep | None = None

    @property
    def previous(self) -> FinalizedTaskStep:
        if not self.maybe_previous:
            raise ValueError("No previous step")
        return self.maybe_previous

    @property
    def dependencies(self) -> list[str]:
        return self.previous.spawned_task_ids


class PendingTaskStep(TaskStep):
    def finalize(
        self,
        message: str,
        exception: BaseException | None = None,
    ) -> FinalizedTaskStep:
        dump = self.model_dump()
        dump.pop(self.get_class_discriminator())
        return FinalizedTaskStep(
            **dump,
            message=message,
            exception=format_exc(exception),
        )


class FinalizedTaskStep(TaskStep):
    message: str
    exception: str | None = Field(default=None)

    def next_step(self, next_state_name: str) -> PendingTaskStep:
        return PendingTaskStep(
            state_name=next_state_name,
            maybe_previous=self,
        )


class InitialTaskStep(FinalizedTaskStep):
    state_name: Literal[""] = Field(default="")


class Task[T: TaskStep](MagicModel):
    step: T
    workflow_name: str
    task_id: str = Field(default_factory=uuid_str)
    context: dict[str, Any] = Field(default_factory=dict)
    role_permissions: dict[str, Permissions] = Field(default_factory=dict)

    def update_context(self, **kwargs: Any) -> Self:
        self.context.update(kwargs)
        return self

    def with_step[U: TaskStep](self, next_step: U) -> Task[U]:
        return Task(
            step=next_step,
            workflow_name=self.workflow_name,
            task_id=self.task_id,
            context=self.context,
            role_permissions=self.role_permissions,
        )

    def map_step[U: TaskStep](self, fn: Callable[[T], U]) -> Task[U]:
        return self.with_step(fn(self.step))

    def cast[U: TaskStep](self, kind: type[U]) -> Task[U]:
        if not isinstance(self.step, kind):
            raise ValueError(f"Invalid cast {type(self.step).__name__} -> {kind.__name__}")
        return cast(Task[U], self)

    @staticmethod
    def create(
        workflow_name: str,
        message: str,
        context: dict[str, Any] | None = None,
    ) -> Task[InitialTaskStep]:
        return Task(
            workflow_name=workflow_name,
            step=InitialTaskStep(message=message),
            context=context or {},
        )

    def context_get_instance[M: BaseModel](self, model_cls: type[M]) -> M | None:
        if (data := self.context.get(_MODEL_CONTEXT_KEY, {}).get(get_fqn(model_cls))) is not None:
            return model_cls.model_validate(data)
        return None

    def context_put_instance[M: BaseModel](self, model_cls: type[M], instance: M) -> None:
        self.context.setdefault(_MODEL_CONTEXT_KEY, {})[get_fqn(model_cls)] = instance.model_dump()

    def context_pop_instance[M: BaseModel](self, model_cls: type[M]) -> M | None:
        models = self.context.get(_MODEL_CONTEXT_KEY, {})
        data = models.pop(get_fqn(model_cls), None)
        if data is not None:
            return model_cls.model_validate(data)
        return None

    def add_permission(self, role_key: str, permission: LabeledPermission) -> None:
        permissions = self.role_permissions.setdefault(role_key, Permissions())
        permissions.add_permission(permission)
