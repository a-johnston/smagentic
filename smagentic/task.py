from typing import Any, Literal, Self

from pydantic import BaseModel, Field

from smagentic.magic import MagicModel
from smagentic.permissions import Permission, Permissions
from smagentic.util import format_exc, get_fqn, uuid_str

_MODEL_CONTEXT_KEY = "__smagentic_models__"
_PERMISSIONS_KEY = "__smagentic_permissions__"


class SpawnResult(BaseModel):
    workflow_name: str
    status: str
    last_message: str


class TaskStep(MagicModel, abstract=True):
    workflow_name: str
    state_name: str
    task_id: str = Field(default_factory=uuid_str)
    step_id: str = Field(default_factory=uuid_str)
    step: int = 0
    context: dict[str, Any] = Field(default_factory=dict)
    spawned_task_ids: list[str] = Field(default_factory=list)
    role_permissions: dict[str, Permissions] = Field(default_factory=dict)
    maybe_previous: FinalizedTaskStep | None = None

    @property
    def previous(self) -> FinalizedTaskStep:
        if not self.maybe_previous:
            raise ValueError("No previous step")
        return self.maybe_previous

    def get_context(self) -> dict[str, Any]:
        return self.context

    def context_get_instance[T: BaseModel](self, model_cls: type[T]) -> T | None:
        if (data := self.context.get(_MODEL_CONTEXT_KEY, {}).get(get_fqn(model_cls))) is not None:
            return model_cls.model_validate(data)
        return None


class PendingTaskStep(TaskStep):
    @property
    def dependencies(self) -> list[str]:
        return self.previous.spawned_task_ids

    def context_put_instance[T: BaseModel](self, model_cls: type[T], instance: T) -> None:
        self.context.setdefault(_MODEL_CONTEXT_KEY, {})[get_fqn(model_cls)] = instance.model_dump()

    def context_pop_instance[T: BaseModel](self, model_cls: type[T]) -> T | None:
        models = self.context.get(_MODEL_CONTEXT_KEY, {})
        data = models.pop(get_fqn(model_cls), None)
        if data is not None:
            return model_cls.model_validate(data)
        return None

    def add_permission(self, role_key: str, permission: Permission) -> None:
        permissions = self.role_permissions.setdefault(role_key, Permissions())
        permissions.add_permission(permission)

    def finalize(
        self,
        message: str,
        exception: BaseException | None = None,
        context_updates: dict[str, Any] | None = None,
    ) -> FinalizedTaskStep:
        dump = self.model_dump()
        dump.pop(self.get_class_discriminator())
        if context_updates:
            dump["context"].update(context_updates)
        return FinalizedTaskStep(
            **dump,
            message=message,
            exception=format_exc(exception),
        )


class FinalizedTaskStep(TaskStep):
    message: str
    exception: str | None = Field(default=None)

    def next_task(
        self, next_state_name: str, spawned_task_ids: list[str] | None = None
    ) -> PendingTaskStep:
        return PendingTaskStep(
            task_id=self.task_id,
            workflow_name=self.workflow_name,
            state_name=next_state_name,
            step=self.step + 1,
            context=dict(self.context),
            maybe_previous=self,
            spawned_task_ids=spawned_task_ids or [],
        )


class InitialTaskStep(FinalizedTaskStep):
    state_name: Literal[""] = Field(default="")

    @classmethod
    def create(
        cls,
        workflow_name: str,
        message: str,
        context: dict[str, Any] | None = None,
    ) -> Self:
        return cls(workflow_name=workflow_name, message=message, context=context or {})
