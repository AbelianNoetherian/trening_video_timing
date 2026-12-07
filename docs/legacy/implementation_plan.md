# Sprint Video Timing Pipeline — Implementation Plan

*Companion to `sprint_video_timing_project_plan.md`. That document is the design reference (why); this document is the build sequence (what, in what order). No code here — this defines phases, deliverables, and decisions to pin down during implementation.*

## 0. Project Setup

- New standalone repo/folder, own `venv` + `requirements.txt` (per §9 of the plan — no shared code with the training dashboard).
- Initial dependencies to pin: `opencv-python`, `numpy`, `scipy` (Savitzky-Golay, only if/when §5's refinement step is needed), `matplotlib` (velocity/acceleration plots).
- Directory skeleton (module boundaries, not file contents):
  - `calibration/` — fps verification, pixel-to-distance ratio, (later) lens distortion correction
  - `tracking/` — marker detection/tracking per frame
  - `detection/` — start detection (backtrace) and finish detection (threshold crossing)
  - `analysis/` — time/velocity/acceleration computation
  - `export/` — per-rep CSV/JSON output
  - `pipeline.py` — CLI entry point orchestrating the above end to end
  - `validation/` — scripts/notes for comparing pipeline output against Kinovea ground truth
- Decide up front: config format for per-session inputs (video path, known distance, marker HSV range, output paths) — likely a simple YAML/JSON per session rather than CLI flags, since several values (calibration ratio, HSV range) are filmed-session-specific and reused across reruns.

## 1. Prior Art Review

Both files are now in the repo. Assessment against the design doc:

**Keep / reuse as-is:**

- Overall CLI shape: `argparse` + a `TimingResult` dataclass + a `time_sprint()` orchestration function is a reasonable skeleton for `pipeline.py` (phase 7).
- `save_review_frames()` — dumping the decisive start/finish frames as images for eyeballing is exactly the kind of debug artifact phase 7/8 needs. Worth generalizing (e.g. save every Nth frame, or an annotated overlay) rather than dropping.
- `_crossed()` (sign-change test for threshold crossing) is a correct, direction-agnostic implementation of §5.2 as written — reusable for finish detection largely unchanged.

**Reuse with modification:**

- `pick_coordinates.py` is a bare click-to-print tool — no drawing of picked points, no distinction between "start ROI corner," "finish line x," or "calibration reference distance," no structured output. Phase 2 should extend it to write a session config file directly (coordinates + computed `meters_per_pixel`) rather than requiring manual copy-paste into CLI flags.
- Finish detection's blob selection currently takes `max(contours, key=cv2.contourArea)` — largest blob in frame. §8 explicitly calls for nearest-to-previous-position matching instead, to avoid jumping to a spurious blob when clutter enters frame. This needs to change; the HSV masking + contour-finding underneath it is otherwise reusable.
- `verify_fps()` only compares `cap.get(CAP_PROP_FPS)` (container metadata) against an expected value — it does not do the independent cross-check §4 calls for (counting frames between known-duration ticks, e.g. a filmed stopwatch). Metadata-only trust is exactly the failure mode §4 warns about ("phones sometimes silently drop rate in low light" — and metadata can be wrong/unchanged even when actual capture rate drops). Keep the metadata read as one signal, add the frame-counting cross-check as the second.

**Rewrite (confirmed by §10):**

- `find_motion_onset()` / `detect_start_frame()` — frame-differencing motion in a static ROI, forward-scanning with a peak-then-sustain-confirmation check. This is the exact "old" approach §10 says to replace, and it's also a different *mechanism* than the design doc's start detection: the doc tracks the marker's pixel position and accumulates position shift (§5.1), whereas this draft diffs grayscale pixels within a fixed ROI. Not an incremental change — phase 4 is a new implementation, not a tune-up of this one. The dataclass/logging conventions from this function are still worth carrying over.

**Missing entirely (net-new, not a gap in the drafts to fix):**

- No pixel-to-distance calibration / `meters_per_pixel` (§4.2) — draft only produces elapsed time, no distance-based anything.
- No velocity/acceleration curve computation (§6).
- No gap interpolation when the marker isn't found in a frame (§8) — current finish-detection loop just skips frames with no valid contour; `last_centroid_x` only updates on a hit, silently unable to detect a crossing that happens to fall inside a gap.
- No lens distortion handling (deferred anyway per plan §11).

## 2. Calibration Tooling (§4)

Build before any detection work, since everything downstream depends on trustworthy fps and scale.

1. **FPS verification**
   - Read declared fps from video metadata.
   - Cross-check tool: given a video of a running stopwatch (or similar known-duration reference), count frames between two whole-second ticks and compare to the metadata-declared rate.
   - Decide: does this cross-check run once per phone/lighting condition, or per session? (Plan implies "check in low light specifically" — worth codifying as a rule, e.g. re-verify whenever filming conditions change materially.)
2. **Pixel-to-distance calibration**
   - Reuse/adapt `pick_coordinates.py` to click start-line and finish-line pixel x-coordinates on a reference frame.
   - Compute `meters_per_pixel = known_total_distance / (finish_pixel_x - start_pixel_x)`.
   - Validation harness: process a video of someone walking a taped, pre-measured distance at steady pace; compare pipeline-derived distance/speed against the known value. This becomes a standing regression check, not a one-off.
3. Deliverable: a calibration module that, given a video + reference frame + known distances, outputs `{fps_verified, meters_per_pixel}` and flags if the fps cross-check disagrees with metadata beyond some tolerance.

## 3. Marker Tracking (§8, supports §5)

- Per-frame marker (HSV color blob) detection, adapted from `sprint_timer.py`'s existing approach.
- **Nearest-to-previous-frame matching**: when multiple candidate blobs are found, select the one nearest the previous frame's confirmed position rather than the largest — addresses the occlusion/clutter robustness requirement (§8).
- **Gap tolerance**: when no valid blob is found in a frame (marker rotated out of view), interpolate position rather than failing the rep. Decide interpolation method (linear is probably sufficient given 240fps) and a max-gap-length cutoff beyond which the rep should fail loudly instead of silently interpolating through a real tracking loss.
- Deliverable: given a video + HSV range + starting search region, produce a per-frame position trace (with gaps marked/filled) for the full clip.

## 4. Start Detection (§5.1)

- Implement the forward-confirm-then-backtrace design:
  1. Slide a short window over the position trace, accumulate shift.
  2. Confirm "real start" once accumulated shift exceeds threshold (~50cm starting point).
  3. Walk backward from the confirmation point to the last frame where position was still essentially static — that frame is the reported start.
- Threshold and window length are placeholders (§11 — open question) — implement as configurable parameters, not hardcoded, since they'll need tuning against real footage.
- Deliverable: given a position trace, return `start_frame`.

## 5. Finish Detection (§5.2)

- Simple threshold crossing: first frame where tracked position crosses the calibrated finish pixel x-coordinate. Direction-agnostic (don't assume which way "forward" is, in case setup varies).
- Deliverable: given a position trace + finish pixel coordinate, return `finish_frame`.

## 6. Time & Velocity/Acceleration Calculation (§6)

- Elapsed time: `(finish_frame - start_frame) / verified_fps`.
- Velocity curve: windowed position differences (default ~0.1s / 24 frames @240fps), converted via `meters_per_pixel`, divided by window duration. Window size configurable.
- Acceleration: derivative of velocity curve, same windowing.
- Build this as the simple finite-difference version first. Savitzky-Golay smoothing (§6, explicitly "only if needed") is a follow-up step gated on actually seeing noisy curves on real footage — don't build it preemptively.
- Deliverable: given start/finish frames + full position trace + calibration, return `{elapsed_time, velocity_curve, acceleration_curve}`.

## 7. Pipeline Assembly

- Wire phases 2–6 into a single CLI entry point: video + session config in → time + curves + plots + export file out.
- Include a `--debug` style output mode that overlays tracked marker position and detected start/finish frames on the video (or saves annotated frames) — needed for validating against Kinovea and for tuning thresholds in phase 4. Not in the original doc explicitly but necessary to make phase 8 (validation) practical.

## 8. Validation Against Ground Truth (§4, §10)

- Run the same reps through Kinovea manually and compare:
  - Elapsed time (primary check).
  - Start/finish frame numbers directly (more diagnostic than comparing just the final time, since errors could cancel out).
- Use this pass to actually tune the phase 4 thresholds (accumulated-shift distance, window length) against real footage, per open question in §11.
- Decide a tolerance target (e.g. agree with Kinovea within 1-2 frames) before calling the pipeline trustworthy.

## 9. Robustness Hardening (§8)

- Once the golden path works end-to-end, stress-test against real filming conditions:
  - Other people/objects crossing frame (tests the nearest-blob matching from phase 3).
  - Marker briefly occluded (tests interpolation).
  - Confirm camera-movement-during-filming is at minimum detected/flagged, since it invalidates calibration entirely (§8) — even a coarse check (e.g. comparing a fixed background reference point's position across frames) is worth having rather than silently producing wrong output.

## 10. Export / Integration (§9)

- Per-rep export: CSV/JSON keyed by `session_id`/`rep_no`, containing elapsed time and (optionally) the velocity/acceleration curve.
- `timing_method: video240` already exists in the training log schema — confirm the exact field names/shape the dashboard's Sprint Rep form expects, so the export lines up without needing dashboard-side changes.
- Curves themselves stay as saved plots/exports within this project (§9 default plan) — no dashboard surfacing in this phase.

## 11. Deferred / Conditional Work (not part of first working version)

- Lens distortion correction (`cv2.calibrateCamera` / `cv2.undistort`) — only if empirical testing (phase 8/9) shows it matters, particularly relevant if an ultra-wide lens is ever used.
- Savitzky-Golay smoothing of position trace — only if raw finite-difference velocity/acceleration curves prove too noisy.
- MediaPipe Pose marker-free tracking — explicitly out of scope for v1 (§2).
- 100m+ efforts (Garmin FIT post-processing approach) and two-camera/clap-sync setups — separate projects/approaches, not part of this pipeline (§2).

## Suggested Build Order Summary

1. Setup + prior art review (0–1)
2. Calibration tooling, incl. its own validation harness (2)
3. Marker tracking with robustness features (3)
4. Start + finish detection (4–5)
5. Time/velocity/acceleration math (6)
6. End-to-end pipeline wiring with debug/overlay output (7)
7. Validation against Kinovea + threshold tuning (8)
8. Robustness stress-testing (9)
9. Export/integration with training log (10)
10. Revisit deferred items only if evidence from real footage says they're needed (11)

## Open Decisions to Resolve During Implementation

- Config format for per-session inputs (YAML/JSON proposal above — confirm).
- Interpolation max-gap cutoff for marker tracking.
- Start-detection threshold defaults before real-footage tuning (accumulated shift ~50cm is a starting point per §5.1, not final).
- Kinovea-agreement tolerance that defines "trustworthy" (frame-level target).
- Whether camera-movement detection (phase 9) is worth building now or deferred until it's actually caused a bad session.
