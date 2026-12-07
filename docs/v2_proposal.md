# Sprint video analysis — v2 design & plan

## 1. Current state of the repo

| Area | Finding |
|---|---|
| Size | ~700 LOC Python (`impl/`), 2 design docs (`docs/`), 1 commit |
| What works | `calibration.py` (fps metadata + tick-frame cross-check, meters/px from 2 clicks, JSON save), `frame_picker.py` (frame stepping + click coords), `sprint_timer.py` (ROI frame-diff start + HSV-marker finish crossing) |
| Design quality | Docs are good: fps validation, perpendicular-bisector camera setup, forward-confirm-then-backtrace start detection, Kinovea as ground truth. These ideas carry over. |
| Hygiene problems | Whole Windows `venv/` (cv2.pyd, numpy DLLs, pip) is committed; `.gitignore` doesn't ignore it. No `__init__.py` but `calibrate.py` imports `impl.calibration`. No tests, no `pyproject`, `scipy`/`matplotlib` missing from requirements. |
| Functional gaps | Needs a physical HSV marker; outputs only elapsed time; no velocity curve; no limbs/angles; no tracking gaps/occlusion handling; one static camera only (≈20–50 m) |
| Verdict | **Rewrite.** Keep the docs' validation principles and the calibration math. Replace marker tracking with markerless pose estimation. |

## 2. What the target needs (your brief)

1. Video in. Optional context: distance, athlete height, fps, start type, camera mode.
2. Auto-estimate distance/scale when no context is given; use supplied values to validate and override.
3. Continuous velocity (and acceleration) over the rep, plus split times.
4. Limb tracking and joint/segment angles over time.
5. Technique inference: flag inefficiencies and recommend what to work on.

## 3. Library research (current as of late 2026)

### Pose estimation
| Library | License | Notes | Fit |
|---|---|---|---|
| **RTMLib** (RTMPose / RTMO / RTMW via ONNX Runtime) | Apache-2.0 (code). Whole-body 133-kp weights are **non-commercial** | No PyTorch needed; CPU-friendly (RTMPose-m ≈ 11 ms/frame on i7). **Halpe26** body model includes heel and toe keypoints, which ground-contact detection needs. | ★ Best accuracy/effort for a Python backend |
| **MediaPipe Pose Landmarker** (`@mediapipe/tasks-vision`) | Apache-2.0 | 33 landmarks incl. heel and foot index, plus 3D "world" coordinates. First-party JS with WebGPU; runs fully in the browser. Slightly less accurate than RTMPose on fast, blurry limbs. | ★ Best for a zero-server web app |
| Ultralytics YOLO11/YOLO26-pose | **AGPL-3.0** (weights too) | Easy to use, but the licence obliges you to open-source any hosted service built on it | Avoid unless the project is fully AGPL |
| ViTPose / Sapiens | Apache / CC-BY-NC | Highest accuracy, heavy, GPU only | Overkill |

### Higher-level biomechanics tools (reuse instead of rebuild)
- **Sports2D** (BSD-3, actively maintained, `pip install sports2d`). Built on RTMLib. Gives per-frame joint and segment angles; person tracking with gap interpolation; pixel→metre conversion **from athlete height alone**; automatic floor angle and floor level from foot contacts; depth/perspective compensation; optional OpenSim IK. Covers about 60% of the hard work.
- **SprintLab** (MIT, 2025–26). Electron + React + FastAPI + RTMLib. Already does ground-contact and flight times, step length and frequency, joint angles, CoM speed, calibration line, and static/flying timing. It is the closest prior art to your idea; read its `limitations-improvement-paths.md` before designing anything.
- **VideoRun2D** (academic): validated sprint joint angles vs. marker-based mocap (useful as a validation reference).
- Kinovea remains the ground-truth tool.

### Supporting libraries
- Video I/O: `PyAV` / `ffmpeg` (exact per-frame timestamps; handles iPhone VFR and slo-mo), `opencv-python`.
- Tracking/ID: ByteTrack (bbox, ~0.3 ms/frame; e.g. via `supervision`, MIT) or Sports2D's built-in tracker.
- Smoothing/derivatives: `scipy.signal` (Butterworth 6–10 Hz low-pass is the biomechanics standard; Savitzky–Golay), One-Euro filter for live preview.
- Camera motion compensation: OpenCV `goodFeaturesToTrack` + `calcOpticalFlowPyrLK` + `estimateAffinePartial2D` on background (masked to exclude the athlete).
- Track geometry: lane lines via Hough/LSD, or a small segmentation model, for homography (lane width is 1.22 m by rule).
- Plots/UI: Plotly; Streamlit or Gradio (Python UI); React + Vite (web).
- Data: Pydantic models, Parquet/CSV export, DuckDB for history.

## 4. Core technical design (shared by all alternatives)

### 4.1 Distance / scale estimation (the "no context" problem)
Fuse several scale sources and report a confidence for each:
1. **User-supplied** distance between two clicked/known points, or total rep distance → highest weight.
2. **Athlete height** (supplied, or default 1.75 m ± 0.1) → per-frame metres/pixel from segment lengths (Sports2D approach). This works even with a **panning** camera because the scale is local to the athlete.
3. **Track markings**: lane width 1.22 m and the 5/10 m hash marks → homography when visible.
4. **Consistency check**: integrated distance from start to finish detection vs. the supplied distance (e.g. 60 m). Report the discrepancy and rescale if you choose the supplied value.

Without any context, the realistic accuracy is roughly ±5–8% (height-based). Supplying the distance brings it to about ±1–2%.

### 4.2 Camera modes
- **Static tripod** (perpendicular bisector, as in your existing doc). Most accurate, but limited to ~20–40 m of usable field.
- **Panning / following** (needed for a full 60 m on one phone). Compensate camera motion with background optical flow, then use body-height scale + step counting. Velocity = step length × step frequency per step, which is robust to panning.
- **Multi-clip** (2–3 phones at 0–20 / 20–40 / 40–60 m), synced by audio clap or start signal. Most accurate for 60 m. Later feature.

### 4.3 Pipeline
```
video ─► decode (PyAV, true timestamps, fps check) ─► person detect + track (pick athlete)
     ─► 2D pose (Halpe26 / MediaPipe 33) ─► gap-fill + Butterworth filter
     ─► camera-motion compensation (if panning) ─► scale fusion (px→m)
     ─► events: start (forward-confirm + backtrace, from your doc), touchdown/toe-off
              (foot velocity + height minima), finish crossing
     ─► kinematics: CoM(hip-mid) position/velocity/acceleration, splits, step length/freq,
              GCT/flight time, joint & segment angles, angular velocity
     ─► technique rules engine ─► report (overlay video, plots, JSON/CSV, recommendations)
```

### 4.4 Technique inference: start rule-based, not ML
Compute these KPIs per step and compare against literature bands, by phase (acceleration 0–10 m, transition 10–30 m, max velocity 30 m+):
- Trunk lean at touchdown (≈30–40° to 10 m → 15–25° → 0–5° at top speed)
- Shin angle at touchdown (forward lean early, near vertical at top speed)
- Touchdown distance (foot ahead of CoM; overstriding flag)
- Thigh separation at toe-off, peak swing thigh angle (≈65–90°)
- Ground contact time vs. flight time ratio, step length/frequency vs. leg length
- Left/right asymmetry (>5–8% flagged)
- Velocity curve shape: τ / v_max via Samozino–Morin mono-exponential fit → horizontal force–velocity profile (F0, V0, Pmax, RF drop)

Each rule outputs: metric, value, expected band, severity, plain-language cue and drill suggestion. An optional LLM layer can turn the JSON into coaching prose later; keep it optional and keep the numbers deterministic.

### 4.5 Accuracy caveats to design around
- Use 120–240 fps with a fast shutter in good light; 30 fps is too coarse for GCT (~100 ms contacts).
- 2D angles are valid only roughly in the sagittal plane. Film side-on; flag frames where the athlete is far off-perpendicular.
- Pose jitter on limbs under motion blur means every metric needs a confidence and a filter.
- Validate against Kinovea and timing gates. Keep the validation harness from your original doc.

## 5. Three alternatives

### A. Local Python app built on Sports2D/RTMLib (recommended starting point)
- **Stack:** Python 3.12, `uv`, RTMLib (Halpe26) or Sports2D as a library, PyAV, scipy, Pydantic. **Streamlit** (or Gradio) local UI with upload, overlay video, Plotly charts and a report. Typer CLI for batch runs.
- **Pros:** Most accurate pose (RTMPose); full control; free; private; works offline; existing calibration code reusable. Upgrading to an HF ZeroGPU Space or a Docker host later is straightforward.
- **Cons:** Needs a laptop and a Python install. CPU processing of a 240 fps × 10 s clip (2,400 frames) takes ≈1–2 min.
- **Cost:** $0.
- **Effort:** ~4–6 weekends for MVP (timing + velocity + angles + 10 rules).

### B. Browser-only web app (static hosting, in-browser AI)
- **Stack:** React + TypeScript + Vite. MediaPipe Pose Landmarker (WebGPU/WASM) in a Web Worker; WebCodecs/ffmpeg.wasm for frame-accurate decode. Analysis math in TS (or Pyodide to reuse Python). Hosted on **GitHub Pages / Cloudflare Pages**. Data stays in IndexedDB, optionally exported to JSON.
- **Pros:** $0 forever, no server, videos never leave the device, works on phone/tablet at the track, shareable URL.
- **Cons:** MediaPipe is less accurate than RTMPose on blurred fast limbs. Mobile browsers struggle with long 240 fps clips. Signal processing must be written in TS. Harder to debug.
- **Cost:** $0.
- **Effort:** ~6–8 weekends.

### C. Hosted dashboard: web frontend + Python inference backend
- **Stack:** Python core library (same as A) behind FastAPI with a job queue. Frontend: React (or reuse/fork **SprintLab**'s frontend, MIT). Hosting options:
  - HF Spaces Gradio on **ZeroGPU**: free, but 5 GPU-min/day quota, and free CPU Spaces now require PRO.
  - Cheap VPS (Hetzner ~€4–8/mo, CPU ONNX).
  - Modal or other serverless GPU (pay per second; check its current free credit).
  - Storage: Cloudflare R2 (free tier) or Supabase. Auth: Supabase/Clerk free tiers.
- **Pros:** Best accuracy, history across sessions, coach/athlete sharing, and it integrates with your training dashboard via API.
- **Cons:** Most engineering (auth, uploads, queue, storage, privacy). Ongoing cost and maintenance; uploading 240 fps videos is slow on track Wi-Fi.
- **Cost:** $0–10/mo.
- **Effort:** ~8–12 weekends.

### Comparison
| | A Local Python | B Browser-only | C Hosted |
|---|---|---|---|
| Pose accuracy | ★★★ | ★★ | ★★★ |
| Cost | $0 | $0 | $0–10/mo |
| Privacy | ★★★ | ★★★ | ★ |
| Use at the track on a phone | ✗ | ★★★ | ★★ |
| Build effort | Low | Medium | High |
| Path to the others | → C easily | Standalone | Includes A |

## 6. Recommendation

Build **A as the core library, packaged so it becomes C later**:
1. `sprintkit/` pure-Python package (no UI): decode → pose → events → kinematics → rules → report JSON.
2. Streamlit UI on top for local use now.
3. When it's validated, wrap the same package in FastAPI/Gradio and deploy to a ZeroGPU Space or a €5 VPS (= C) without rewriting the analysis.

Before writing any code, spend a day running Sports2D and SprintLab on 2–3 of your own clips. If SprintLab already covers ~80%, forking it (MIT) and adding your scale fusion, panning support, start detection and rules engine is the fastest route.

## 7. Proposed MVP roadmap (Alternative A)
0. Repo cleanup: remove `venv/`, fix `.gitignore`, add `pyproject.toml` (uv), pytest, ruff, CI.
1. Decode + fps/timestamp validation (port `calibration.py`).
2. Pose + athlete selection + filtering (RTMLib Halpe26). Overlay video export.
3. Scale fusion (height / user distance / two-point click) and consistency report.
4. Events: start (your backtrace algorithm on hip-midpoint), touchdown/toe-off, finish.
5. Kinematics: velocity/acceleration curves, 5/10 m splits, step metrics, angles, F–V profile.
6. Rules engine (~10 KPIs) and markdown/HTML report.
7. Streamlit UI.
8. Validation vs. Kinovea and timing gates; tune thresholds.
9. Stretch: panning camera mode, multi-clip sync, hosted deployment.

## 8. Decisions (settled 2026-12-07)
- **Alternative A**, personal use only. Local Python + Streamlit UI + CLI.
- **Cross-platform from day one** (Windows now, Ubuntu later). Use pathlib only, no Windows-only APIs, `uv` lockfile, GitHub Actions CI on `ubuntu-latest` and `windows-latest`. GPU is optional: onnxruntime CPU by default; CUDA on Ubuntu (or DirectML on Windows) through a config switch.
- **Camera modes:** `static` and `panning`, auto-detected from background motion with a manual override.
  - Static: fixed px→m (2-point click or height), direct position tracking.
  - Panning: background optical-flow compensation + athlete-height scale + step-based velocity. Photocell gates act as the absolute distance anchors.
- **Frame rate:** accept any fps (30/60/120/240). The capture rate comes from, in priority order: user override > Android `com.android.capture.fps` tag > per-frame PTS timestamps > container fps. Error bars scale with 1/fps, and metrics that the fps can't support are disabled or flagged:

  | fps | frame | event timing (±½ frame, before sub-frame interp.) | 2-event time | GCT (~100 ms) |
  |---|---|---|---|---|
  | 30 | 33.3 ms | ±17 ms | ±33 ms | disabled |
  | 60 | 16.7 ms | ±8 ms | ±17 ms | flagged low-confidence |
  | 120 | 8.3 ms | ±4 ms | ±8 ms | OK |
  | 240 | 4.2 ms | ±2 ms | ±4 ms | good |
  Sub-frame linear interpolation of line crossings roughly halves these errors. Velocity error is dominated by scale and pose noise rather than fps, and is reported as a band on the curve.
- **Photocell input (manual):** a table of gate distance (m) → time (s), plus start type (first-movement / gun / beam-triggered, with an offset, e.g. a beam 0.5 m behind the line). Uses:
  1. align the video time origin
  2. least-squares correction of the distance scale
  3. residual report per gate (video vs. gates)
  4. optional "trust gates" mode that pins the curve to the gate splits
- **File input (Samsung Galaxy):** USB-C file transfer (MTP), copying the **original** from `DCIM/Camera`. Don't use Gallery "edit/save", WhatsApp, or Quick Share with conversion, because those re-encode the clip and can bake in slow-motion playback. The app has an `inbox/` folder: on ingest it hashes and copies the clip into `library/<date>/<clip>/`, reads metadata (fps, resolution, codec, capture fps), and warns if the file looks re-encoded (e.g. container 30 fps with a slow-mo duration). The phone copy can then be deleted. A Google Drive or OneDrive desktop-synced folder can be pointed at as the inbox later.
- **Output per rep:**
  - `annotated.mp4`: skeleton + joint angle arcs/labels, speedometer gauge (current & max m/s, km/h), scrolling velocity and acceleration chart with playhead, distance/split markers, event flags (touchdown, toe-off, start, finish). Rendered in real-time and slow-motion versions, H.264 via PyAV/ffmpeg.
  - `report.html`: interactive Plotly curves, step table, technique findings + cues.
  - `metrics.json` / `timeseries.parquet` / CSV.
  - A Streamlit viewer that syncs the video playhead with the charts.

- **Footage storage:** clips, library, and outputs live outside the repo (configurable `data_root`, e.g. `~/sprint_data`). The repo `.gitignore` excludes `*.mp4`, `*.mov`, and `data/`. Tests use small synthetic clips generated at test time.
- **Device: Galaxy S25, Slow motion mode, FHD (1920x1080) @ 240 fps.**
  - Use "Slow motion", **not "Super slow-mo"** (960 fps is interpolated, so frames are fake for timing).
  - Pixel budget (static, landscape, athlete height ≈ 1.8 m):

    | field width framed | px/m | athlete height in px | note |
    |---|---|---|---|
    | 10 m | 192 | ~345 | good limbs/angles |
    | 20 m | 96 | ~170 | OK for timing/velocity, angles usable |
    | 30 m | 64 | ~115 | timing OK, angles noisy (flagged) |

    So use static mode for ≤20 m zones (or flying segments), and panning mode for full 60 m runs with detailed technique.
  - Recommended capture settings: lock exposure/focus (tap-and-hold), bright light (240 fps needs ≈1/480 s shutter or faster), stable tripod, landscape, main 1x lens.
  - First implementation task: run `ffprobe` on your real S25 clips to confirm how Samsung stores the capture rate and any slow-motion playback segment, then lock the fps-detection logic to it.

## 9. Implementation status (v0.2)

Implemented as the `sprintkit` package (see the README for usage). Compared with the plan above:

* Done: ingest (inbox -> dated library, dedupe, re-encode/slow-motion detection), fps from per-frame timestamps
  or the Android capture-fps tag, YOLOX + RTMPose Halpe26 via RTMLib, tracking with occlusion bridging and
  athlete selection, camera-motion compensation (static/panning auto-detect), scale fusion (height + two
  points), photocell fitting (movement-zero and free-offset modes, optional pinning), start detection
  (forward-confirm + backtrace + constant-acceleration sub-frame fit) with start-line offset, contact detection,
  step metrics, joint angles, velocity/acceleration with 95 % bands, F-V profile, technique rules, annotated
  real-time/slow-motion video, HTML report, CSV/JSON, Typer CLI and Streamlit UI.
* Validation: automated tests run the whole pipeline on synthetic videos with exactly known kinematics
  (static and panning, 30-240 fps, photocells, calibration lines). Validation on real footage against
  photocells/Kinovea is the next step.
* Not yet: multi-clip sync, track-marking homography, lens-distortion correction, hosted deployment.
