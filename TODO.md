- Blocked-task re-queueing is simple (re-check on every `StopAction`): fine for now, but it won't scale to many
  blocked tasks.
  - USER: I agree the re-queue mechanism should be improved, although it isn't a high priority change.
  - Done: a stuck child (or any task) can now be cancelled (`smagentic cancel`, `POST /tasks/{id}/cancel`), and a
    step finalized by hand goes through the runner, so a waiting parent wakes up. An agent state can set `timeout`.
- SqliteTaskStore doesn't have parent/child linkage yet
  - `resolve_spawns` uses the default `get()`-based implementation. A `parent_task_id` column would be needed for
    efficient queries at scale.
- No error propagation from child to parent
  - If a spawned sub-workflow errors (`StopAction` with exception), the parent still gets unblocked and sees the
    results, but there's no built-in policy for "fail parent if any child fails."
  - USER: We can add an optional argument to `spawn_workflow` to indicate if errors should be passed along or fail
    the parent run.
- A parent that fails or is cancelled leaves its running children running. They're recorded on its stopped step, so
  resubmitting that step joins them, but there is no "cancel the children too".
- devbox has no `start` for a stopped container, so smagentic replaces it (from the node's start revision). A
  `devbox start` would let a node keep its working tree across a host reboot.
