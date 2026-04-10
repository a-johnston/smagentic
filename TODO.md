permissionr refactor
- fix errors lol
- update CLI


- No timeout or cancellation for spawned sub-workflows
  - A stuck child blocks the parent forever. The blocked re-queue mechanism is simple (re-check on every `StopAction`) — fine for now but won't scale to many blocked tasks.
  - USER: I agree the re-queue mechanism should be improved, although it isn't a high priority change. For the stuck/blocked workflow, we currently allow the user to submit their own finalized step for the workflow, but there's no cancel mechanism for a step in flight. This would vary by implementation but could be good to add to the api. I think this is good to track but not high prio. 
- SqliteTaskStore doesn't have parent/child linkage yet
  - `resolve_spawns` uses the default `get()`-based implementation. A `parent_task_id` column would be needed for efficient queries at scale.
- No error propagation from child to parent
  - If a spawned sub-workflow errors (`StopAction` with exception), the parent still gets unblocked and sees the results — but there's no built-in policy for "fail parent if any child fails."
  - USER: We can add an optional argument to `spawn_workflow` to indicate if errors should be passed along or fail the parent run.
- USER: AcpAgent.close is unused outside of its test
