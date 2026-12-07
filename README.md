# sprintkit — sprint video timing & technique analysis

Local, cross-platform (Windows / Ubuntu) tool that takes phone video of a sprint (30–240 fps, static
tripod or panning) and produces timing, a continuous velocity/acceleration curve, joint angles and
technique feedback. Optional context (distance, athlete height, fps, photocell splits) improves accuracy.

Status: **Phase 0 — skeleton.** Design and roadmap: [`docs/v2_proposal.md`](docs/v2_proposal.md).
The original prototype is kept in [`legacy/`](legacy/).

## Setup

Requires [uv](https://docs.astral.sh/uv/) (Python is installed automatically).

```bash
uv sync
uv run sprintkit init          # creates ~/sprint_data/{inbox,library,outputs}
```

Set `SPRINTKIT_DATA_ROOT` or pass `--data-root` to use another folder. Video files never go in the repo.

## Getting clips off the phone (Galaxy S25)

Film in **Slow motion** mode (FHD 240 fps), not Super slow-mo. Connect via USB-C, choose
"File transfer", and copy the original files from `DCIM/Camera` into the `inbox/` folder. Avoid
sharing via messaging apps or saving from the Gallery editor — those re-encode the clip.

## Development

```bash
uv run pytest
uv run ruff check && uv run ruff format --check
```
