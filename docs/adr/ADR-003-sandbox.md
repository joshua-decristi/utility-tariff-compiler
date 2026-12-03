# ADR-003: Sandbox for model-written code (Code Mode)

- Status: Accepted (2026-12-03). The owner approved the recommended option: a fresh Docker container per instance on OrbStack.
- Host: macOS 27 on Apple Silicon. Found installed (2026-12-03): Docker 29.8 with OrbStack (current context) and
  Docker Desktop contexts, Podman 5.8 (`applehv` machine), Node 22, `/usr/bin/sandbox-exec`. Not installed: colima,
  Apple `container`, wasmtime, Deno.

## Context

Code Mode gives the model one tool, `run_python`. The model writes a short program that calls the agent's five
host-side tools (`search`, `read_page`, `check`, `bill`, `submit`; `src/tariff_compiler/agent/tools.py`) through a
small typed Python API, and only what the program prints comes back to the model. Model calls stay on the host,
behind the existing guard, ledger and cache. The tools stay on the host too: they need the page index, the verifiers
and the PySAM bill engine, none of which belong inside the sandbox.

## Threat model

The program is untrusted. Assume it may be wrong, adversarial (a document can carry injected instructions), or try
to loop, allocate without bound, or read anything it can reach. Requirements:

| Need               | Meaning                                                                                                                                                                                                                                                                                                                                             |
| ------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| No network         | No sockets out, no DNS. Not even to localhost or the host's services                                                                                                                                                                                                                                                                                |
| No file system     | Nothing from the host beyond what is passed in: no repository, no `.env`, no API key, no `data/`, no `bench-v0/`, no answer key, no caches, no home directory                                                                                                                                                                                       |
| No secrets         | Empty environment; the host's environment variables are never passed through                                                                                                                                                                                                                                                                        |
| Bounded resources  | CPU time, memory, process count, wall clock and printed-output size are capped; hitting a cap ends the run with a code                                                                                                                                                                                                                              |
| Narrow boundary    | The only way out is one channel of JSON messages to the host. The host checks each one against the five tool schemas, runs it with `tools.call` on that instance's `Workspace`, and logs ids, codes and numbers (as `ToolResult.codes` already does). Unknown tools, malformed or oversized messages and calls over the limit are refusals, counted |
| Fresh per instance | A sandbox is created for one instance and destroyed after; never reused                                                                                                                                                                                                                                                                             |

Out of scope: escapes through kernel or hypervisor bugs, side channels, and the host process itself.

## Boundary (same for every option)

The sandbox runs `python -I` on a single stub file plus the model's program, with stdin/stdout as the only channel.
The stub defines `search`, `read_page`, `check`, `bill`, `submit`; each writes one request line and blocks for one
reply line. The program's own `print` goes to a capture buffer, returned capped at `RESULT_CHARS` in the final
message. The host side is a loop over these lines; it never evaluates anything the sandbox sends.

## Options

### 1. Local container with no network

- **Install:** nothing new. OrbStack, Docker Desktop and Podman are already present; colima would also work. Pull
  one image (e.g. `python:3.13-slim`) once, pinned by digest, and run with `--pull never` (no runtime pulls).
- **Run:** `docker run --rm -i --network none --read-only --tmpfs /tmp --cpus 1 --memory 512m --memory-swap 512m
--pids-limit 64 --cap-drop ALL --security-opt no-new-privileges --user 65534 <image@digest> python -I /stub.py`,
  stub and program sent on stdin; no bind mounts, no `-e`.
- **Guarantee:** Linux namespaces and cgroups inside a Linux VM that all containers share. `--network none` leaves
  only loopback. The container sees no host files unless mounted. An escape from the container lands in that VM,
  which (with these tools' default file sharing) can see parts of the macOS home directory; unverified how much
  for each tool.
- **Apple `container`:** one lightweight VM per container (stronger than a shared VM), needs macOS 26+, which the
  host meets. Its command reference documents `--cpus`, `--memory`, `--read-only`, `--rm`, but no way to switch
  networking off (`--no-dns` only). Unsure whether that is possible; not recommended until it is documented.
- **Cost / latency:** $0. Start-up roughly a few hundred ms to ~1 s per instance (not measured here).
- **Determinism / replay:** full CPython 3.13, same code as the host. Set `PYTHONHASHSEED=0` and seed `random` in the
  stub. Wall-clock caps are the only non-deterministic edge (a program near the limit may differ between runs).

### 2. Managed remote sandbox service

- **Examples:** E2B (Firecracker microVMs), Modal Sandboxes (gVisor), Daytona; isolation as each vendor documents
  it, not verified here.
- **Install:** a vendor SDK in `uv.lock`, an account and a second API key in `.env`.
- **Guarantee:** a VM or user-space kernel on someone else's machine; nothing on the owner's disk is reachable.
- **Boundary:** the host must stream stdin/stdout to a remote process over the network; each tool call is a network
  round trip (tens to hundreds of ms).
- **Data:** every page the program reads travels to the vendor, a party the documents do not go to today.
- **Cost:** per-second compute billing outside the project's ledger and guard (prices not checked). Cold starts
  vary by vendor.
- **Replay:** needs the service, or a local transcript cache (below).

### 3. WASM runtime with the channel as host I/O

- **Install:** `wasmtime` (Homebrew or release binary) plus a CPython WASI build (WASI is a tier 2 CPython platform
  from 3.13); or Pyodide (Emscripten, tier 3 upstream) under Node 22 (present) or Deno.
- **Guarantee:** default deny. A WASI module has no sockets and sees only the directories pre-opened for it (none
  here). Limits from the runtime: `wasmtime run -W fuel=N -W max-memory-size=B -W timeout=T` (flag names checked
  against current docs; confirm with `wasmtime run -W help`). Runs as an ordinary subprocess, no VM.
- **Boundary:** the CPython WASI build cannot easily call custom host imports without a C extension, so the channel
  is stdin/stdout of the `wasmtime` subprocess, same as above. Pyodide can call JS functions directly, but then the
  Node/Deno process must be locked down too (Deno's permission flags would do it; Node's permission model is newer,
  unsure how complete).
- **Cost / latency:** $0. CPython in WASM starts and runs slower than native (not measured here); adequate for a
  program that mostly waits on tools.
- **Determinism / replay:** best of the four: fuel gives a deterministic CPU cap. No threads, no subprocesses, limited
  stdlib (no `ssl`, `socket` stubs); model programs that use them fail, which is acceptable.

### 4. `sandbox-exec` (Seatbelt) profile around a subprocess

- **Install:** nothing; it ships with macOS. The man page has marked it deprecated for years, yet browsers and
  coding agents still use it; the profile language is not publicly documented.
- **Guarantee:** the kernel denies network and file access outside an allowlist. But the allowlist must include the
  Python interpreter and its stdlib, which live under the repository's `.venv` or uv's cache, so the profile is
  fragile to get right. It sets no memory cap (`RLIMIT_AS` is reportedly not enforced on macOS; unverified) and
  shares the user's account and kernel. CPU via `RLIMIT_CPU`; memory only via an RSS watchdog like the bill engine's.
- **Verdict:** not enough alone. Possibly a second layer later.

## Replay from the cache

For every option, record each run's boundary transcript (program id, each tool call's codes, printed-output hash) as
spans. A $0 replay re-runs the cached model reply's program in the sandbox; tool results are deterministic functions of
the workspace. Optionally cache the printed output keyed by (sandbox image or runtime digest, program hash, instance
id), as the bill cache does, so replay does not need the sandbox. A cache miss is counted, never a paid call.

## Recommendation

**Option 1, a local container with `--network none`, on the already-installed OrbStack context** (Docker Desktop or
Podman equally acceptable).

- Real CPython 3.13, so the model's code behaves as ordinary Python; nothing new to install; $0; a well-known, easily
  audited set of flags for network, memory, CPU and processes; the boundary is plain stdin/stdout.
- Option 3 is the fallback if the owner prefers no container VM, or wants deterministic CPU limits; it costs a new
  runtime install and a less complete Python.
- Option 2 is rejected: document text to a new party, a second paid service outside the guard, and the network on
  every tool call. Option 4 is rejected as the sole layer (above).

**The owner must approve:** (a) the runtime (OrbStack, Docker Desktop or Podman), (b) one image pull, with the digest
recorded in the repository, and (c) the limits: 1 CPU, 512 MiB, 64 processes, wall clock per `run_python` call, and
the same tool-call and $ limits as the tool-calling agent.

**Out of scope:** model calls from inside the sandbox; package installs inside it; reusing a sandbox across instances;
running the bill engine or verifiers inside it; hosts other than macOS on Apple Silicon; defence against VM or kernel
escapes.

## Pinned image

Pulled once on 2026-12-03 with `docker pull --platform linux/arm64 python:3.13-slim` (OrbStack, linux/arm64):

- Reference: `python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7`
- Image id: `sha256:4be5d4ca113d1a039585fa443f597720537df7936dbd24c078a17aae840bbb1d`
- Python inside the image: 3.13.18

Both are constants in `src/tariff_compiler/sandbox/container.py`; every run uses `--pull never`, and a missing or
different image refuses the run. `--log-driver none` and `--ipc none` were checked on OrbStack with attached stdio and
both work, so the run line keeps them.

Where the run line differs from the one above, and why:

- No `--rm`: the container must still exist after exit so the host can read its exit code and OOM flag; the host
  removes it on every path.
- No `--tmpfs /tmp`: stricter; `/tmp` is read-only like the rest of the root.
- `--sig-proxy=false`, and the client started in its own session: a host Ctrl-C never reaches the program.
- `-e PYTHONHASHSEED=0` with `python -s -P` in place of `-I`: `-I` implies `-E`, which would ignore the fixed hash
  seed; `-s -P` keep the user site and the script directory off `sys.path`. The value is a constant, not host
  environment.
- The guest travels as normalised `-c` source (docstrings removed, re-printed by `ast.unparse`) instead of a stub
  file, so no file is mounted and a comment edit does not change the pinned hashes.
- `--ulimit cpu=60:720`: 60 s of CPU per program, which the guest re-arms at each program, under 720 s per container.
- A container that ends early (a program stopped by a limit, a crash, or a bad frame) is replaced within the same
  instance; the replacement still serves only that instance.

The lifecycle is otherwise this ADR's: one container per instance, never reused across instances, always removed.
