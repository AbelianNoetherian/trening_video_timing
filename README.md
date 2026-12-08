# sprintkit — sprint video timing & technique analysis

Local, cross-platform (Windows / Ubuntu / macOS) tool that turns phone video of a sprint into:

* **timing** – first-movement detection, splits every 5 m, finish time for a given distance, with error bars
* a **continuous velocity and acceleration curve** (plus within-step speed) and a force–velocity profile
* **step metrics** – ground contact / flight time, step length and frequency, touchdown distance
* **joint and segment angles** – trunk, thigh, shin, knee, hip, ankle, elbow – over time and at touchdown
* **technique feedback** – phase-specific findings (acceleration / transition / top speed) with cues and drills
* an **annotated video** (skeleton, angles, speedometer, live velocity/acceleration chart, contacts) in real
  time and slow motion, an interactive **HTML report**, and CSV/JSON data

It works with a **static tripod** or a **panning** camera, at **30–240 fps**, with no context at all – and gets
more accurate with optional context: rep distance, athlete height, start/finish lines or two known points, and
**photocell (timing gate) splits**.

Design notes and the research behind it: [`docs/v2_proposal.md`](docs/v2_proposal.md). The original prototype
is kept in [`legacy/`](legacy/).

## Setup

Requires [uv](https://docs.astral.sh/uv/) (it installs Python automatically).

```bash
uv sync
uv run sprintkit init                  # creates ~/sprint_data/{inbox,library,outputs}
uv run sprintkit profile --height 1.83 --mass 80   # your height makes distances much more accurate
```

Set `SPRINTKIT_DATA_ROOT` or pass `--data-root` to use another folder. **Video files never go in the repo.**

The pose models (RTMPose + YOLOX, ONNX, Apache-2.0) are downloaded automatically on the first analysis
(~150 MB) and cached. Everything runs on the CPU by default; on a machine with an NVIDIA GPU install
`onnxruntime-gpu` and use `--device cuda`.

## Filming (Galaxy S25)

* Camera app → **Slow motion** (FHD, 240 fps). Not *Super slow-mo* – those frames are interpolated.
* **Side-on**: camera perpendicular to the running direction, landscape, main 1x lens, good light.
  Tap-and-hold to lock focus/exposure.
* **Static**: tripod at the middle of the section, frame ≤ 20 m for reliable angles (the athlete should be
  ≥ 150 px tall; 250+ is better). **Panning**: follow the athlete smoothly, keep them roughly the same size.
* Include a few still frames before the start so the first movement is detected.
* Other people in view are fine – the athlete is the person covering the most ground (or click on them).

## Getting clips off the phone

Connect via USB-C → "File transfer" → copy the **original** files from `DCIM/Camera` into `~/sprint_data/inbox`
(then you can delete them from the phone). Don't use messaging apps or "save" from the Gallery editor – those
re-encode the clip and may bake in slow-motion playback (sprintkit detects that and warns).

```bash
uv run sprintkit ingest      # moves inbox/ clips to library/<date>/<clip>/ (duplicates are skipped)
uv run sprintkit list
```

## Analysing

**Browser UI:** `uv run sprintkit app` – pick a clip, fill in what you know, click points on a frame for
calibration, run, then watch the annotated video and browse the charts with a frame-by-frame scrubber.

**CLI:**

```bash
uv run sprintkit analyze 20261008_151249_1                       # no context
uv run sprintkit analyze my_60m --distance 60                    # time the finish at 60 m
uv run sprintkit analyze my_60m --gates "10:1.92,20:3.08,30:4.12" # photocell splits (time 0 = first movement)
uv run sprintkit analyze fly30 --gates "0:0,10:1.05,20:2.10,30:3.15" --gate-zero free
uv run sprintkit analyze zone --mode static --calib "312,880,1650,884,20" --lines   # start/finish lines 20 m apart
```

Results go to `library/<date>/<clip>/analysis/` (or `outputs/<clip>/`): `report.html`, `annotated_slowmo.mp4`,
`annotated_realtime.mp4`, `metrics.json`, `timeseries.csv`, `steps.csv`. Pose estimation is cached, so
re-running with different context takes seconds.

### Inputs (all optional)

| Input | CLI | Effect |
|---|---|---|
| Capture fps | `--fps` | Overrides metadata (normally read from the file, incl. Samsung's capture-fps tag). |
| Camera mode | `--mode static\|panning` | Normally auto-detected from background motion. |
| Rep distance | `--distance` | Times the finish (hip passes the distance from the start line). |
| Athlete height / mass | `--height`, `--mass`, or `sprintkit profile` | Height sets the pixel→metre scale (default 1.75 m ± 4 %). Mass only affects the F–V profile. |
| Two known points | `--calib x1,y1,x2,y2,metres` | Fused with the height scale. With `--lines` (static): start/finish lines, timed at torso crossing. |
| Photocells | `--gates "d:t,..."`, `--gate-zero movement\|free`, `--trust-gates` | Corrects the distance scale and aligns timing; residuals per gate are reported. `free` fits the time offset (≥ 3 gates). `--trust-gates` pins the curve through every split. |
| Start | `--start-frame`, `--start-offset` | Manual first-movement frame; how far the hip is behind the line in the set position (default: estimated from front foot / hands). |
| Athlete | `--hint frame,x,y` | Pick the athlete if several people are in view. |
| Range | `--trim a,b` | Analyse only these frames. |
| Resisted | `--resisted` | Sled runs: skip the force–velocity profile. |
| Models | `--quality`, `--device`, `--det-model`, `--pose-model`, `--pose-input` | Model size / GPU / custom ONNX models. |

Everything can also be stored in a JSON file and passed with `--context` (see `context.json` in any output
folder for the format).

## Accuracy

Each frame is `1/fps` long, so single-event timing has a quantisation error of ±½ frame; detected events
(first movement, touchdown) add about one more frame. Velocity error is dominated by the distance scale (height
± 4 % → ~± 4 % speed; photocells or known points bring it to ~1–2 %) and pose noise, and is drawn as a 95 %
band on every curve.

| fps | frame | start/finish event | contact times |
|---|---|---|---|
| 30 | 33 ms | ± 35 ms | not reported |
| 60 | 17 ms | ± 18 ms | low confidence |
| 120 | 8 ms | ± 9 ms | OK |
| 240 | 4 ms | ± 5 ms | good |

Joint angles are 2D projections: they are valid when the athlete runs perpendicular to the camera.

## How it works

1. **Probe** – real per-frame timestamps (handles variable frame rate and baked slow motion).
2. **Detect + track** – YOLOX person boxes ~60×/s, a constant-velocity tracker with gap bridging, and athlete
   selection by ground covered (camera-motion compensated).
3. **Camera motion** – background feature tracking (athlete masked) → frame-to-frame similarity transforms;
   static vs. panning is classified from the accumulated motion.
4. **Pose** – RTMPose Halpe26 (body + heels + toes) on the athlete box every frame; left/right swap repair,
   gap filling, zero-lag Butterworth filtering.
5. **Scale** – pixels/metre from body segment lengths and your height, fused (inverse-variance) with known
   points; photocells then correct the scale and timing origin.
6. **Events** – start: forward-confirm (0.5 m within 1 s), backtrace to the last still frame, then a
   constant-acceleration fit for sub-frame onset; contacts: lowest foot point at ground level and foot nearly
   stationary; finish/splits: interpolated crossings.
7. **Kinematics** – hip (centre-of-mass proxy) distance → speed (1.2 Hz trend + 6 Hz within-step) →
   acceleration; mono-exponential velocity fit → F0, V0, Pmax (Samozino/Morin method).
8. **Technique rules** – per-phase medians vs. reference ranges (trunk lean, shin angle, touchdown distance,
   contact time, thigh lift, vertical oscillation, asymmetry, acceleration capacity, speed maintenance).

## Limitations

* Single camera, 2D: depth, rotation and out-of-plane movement are not measured.
* The hip is used as a centre-of-mass proxy; finish timing is at the hip passing the distance (torso crossing
  when start/finish lines are clicked).
* Technique ranges are broad coaching guidelines, not individual norms – findings are prompts to look at the
  video, especially those marked low confidence.

## Development

```bash
uv run pytest
uv run ruff check && uv run ruff format --check
```

The test suite renders synthetic sprint videos with exactly known speed, steps, contact times and camera
motion, and runs the full pipeline on them (static and panning, 30–240 fps, photocells, calibration lines).
