# sandbox

Runs untrusted Python programs in a fresh Docker container (OrbStack): no network, read-only root, no mounts, no host
environment, capped CPU, memory, processes, wall clock and printed output. The host talks to the container over one
channel of JSON lines on its stdin and stdout, and never evaluates what the container sends. It knows nothing about
tariffs: the API a program calls is served by the caller's `on_call`.

## What it does

- `container.py`: the pinned image (`IMAGE_REF`, `IMAGE_ID`), `Limits`, the exact `docker run` command
  (`docker_args`) and its hash (`ARGS_SHA256`), the guest as normalised `-c` source (`GUEST_SOURCE`,
  `GUEST_SHA256`), the `Process` and `Backend` seams, `DockerBackend`, `preflight()` (reasons Docker cannot run the
  sandbox here) and `sweep_orphans()` (removes containers whose owner process is gone).
- `guest.py`: the program inside the container. It keeps one namespace across programs, defines `search`,
  `read_page`, `check`, `bill`, `submit` and `ToolError`, captures what a program prints (first 6,000 and last 2,000
  characters plus the total), and re-arms a per-program CPU limit. The host never imports it.
- `session.py`: `Sandbox(backend, limits, names, span=...)`. `run(code, calls_left, on_call) -> RunReport` sends one
  program, serves its calls, enforces the deadline, frame size, output cap and call limit, and decides the status
  from host facts. `close()` removes the container. A container lives across `ok` and `error` programs and is
  removed after any other status.
- `cache.py`: `SandboxCache`, one row per program run under a key the caller builds; a row is written once and
  never replaced.
- `probes.py`: the isolation probes (no network, no host env or files, read-only root, unprivileged, fixed hash
  seed, and the memory, pids, CPU and wall caps), each a few programs run in one real container plus a check on
  the reports. `sandbox_check` (`utc sandbox-check`) runs the preflight, the sweep and every probe and writes
  `runs/code-mode-sandbox/check.json`.

## Public interface

`container.Limits`, `container.docker_args`, `container.DockerBackend`, `container.preflight`,
`container.sweep_orphans`, `container.IMAGE_REF`, `container.IMAGE_ID`, `container.GUEST_SHA256`,
`container.ARGS_SHA256`; `session.Sandbox`, `session.Reply`, `session.RunReport`; `probes.PROBES`, `probes.run_probe`,
`probes.sandbox_check`; `cache.SandboxCache`.

## What it does not do

- It never pulls an image at run time (`--pull never`) and never builds one.
- It does not build cache keys, choose tools, or decide what a call means; callers do.
- It does not defend against escapes through the VM or kernel.
