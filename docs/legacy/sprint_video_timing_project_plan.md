# Sprint Video Timing Pipeline — Project Plan

*Automated frame-accurate sprint timing and velocity analysis from 240fps phone video. A separate project from the training dashboard — different dependencies, different execution cadence, connected only via data export.*

## 1. Purpose

Kinovea already solves manual frame-accurate timing well. This project exists to go a step further:

- **Automate** start and finish detection instead of manual scrubbing
- **Output more than a single time** — full velocity (and derived acceleration) curves across a rep, not just elapsed time
- **Integrate directly** with the existing training log, rather than reading a number off a screen and retyping it

Kinovea remains useful throughout as a manual ground-truth check while this is built and validated.

## 2. Scope

**In scope:** short-to-medium efforts fully framable in one static camera shot — realistically 20–50m, covering ACC and MV work.

**Out of scope for this project specifically:**
- 100m+ efforts — a single frame can't resolve both ends with useful precision at that range. Separate approach: post-processing Garmin FIT data to detect true motion onset from the recorded speed/cadence stream, using known track markers (not GPS-estimated distance) for the endpoint.
- Marker-free tracking (MediaPipe Pose) — viable upgrade path later, not needed for a first working version.
- Two-camera/clap-sync setups for longer zones — only worth building if the Garmin approach proves insufficient.

## 3. Filming Setup

- Tripod, camera perpendicular to the **midpoint** of the zone, framing both start and finish in one shot
- **Alignment check:** measure camera-to-start and camera-to-finish distances with a tape measure — if the camera is correctly on the perpendicular bisector, these are equal. Adjust position until they match; this validates the whole geometric setup without needing any trigonometry.
- Prefer the phone's main lens over ultra-wide — less lens distortion (see §7)
- High-vis marker worn on the shoulder, facing the camera, at torso height — matches the athletics convention of timing to torso crossing, and gives a clean, trackable reference point

## 4. Calibration & Validation (before trusting any real data)

Two independent things need validating, not just one:

1. **Frame rate.** Confirm the phone is actually capturing 240fps, not silently dropping rate in lower light. Check the file's own metadata, and/or film something with an independently known duration (a running stopwatch display, counting frames between whole-second ticks) as a cross-check.
2. **Pixel-to-distance scale.** Because the mapping is linear across the whole frame for this setup (§7), calibration is a single ratio:
   ```
   meters_per_pixel = known_total_distance / (finish_pixel_x - start_pixel_x)
   ```
   Validate this against a known-motion test before trusting sprint data — e.g. film someone walking a taped, pre-measured distance at a roughly steady pace and check the pipeline's output against it. Same instinct as the fps check, applied to the other half of the system.

## 5. Detection Pipeline

### 5.1 Start detection
- Track the marker's pixel position frame to frame
- Compute accumulated position shift over a short window
- Confirm a real start once accumulated shift exceeds a threshold (~50cm) — filters out pre-race fidgeting or settling into the start position
- Once confirmed, **walk backward** through frames to pinpoint the exact onset: the first frame immediately preceding the confirmed movement where position was still essentially static

This forward-confirm-then-backtrace approach is the current preferred design — cleaner than a purely forward-scanning threshold check, which is more prone to either false-triggering on small pre-race movements or missing genuine motion that starts more gradually.

### 5.2 Finish detection
Simpler problem: find the first frame where the marker's tracked position crosses the calibrated finish-line pixel coordinate. Direction-agnostic threshold crossing, no backtrace needed.

## 6. Time & Velocity Calculation

- **Elapsed time** = `(finish_frame − start_frame) / verified_fps`
- **Velocity curve**: windowed position differences (e.g. every 0.1s ≈ 24 frames @ 240fps), converted to meters via the calibrated scale, divided by the window duration. A 0.1s window already smooths over a meaningful chunk of a stride cycle without hiding real acceleration trends.
- **Acceleration**: derivative of the velocity curve, same windowing logic
- **Refinement if needed:** raw finite-differences on tracked pixel positions will show some noise (detection jitter plus genuine intra-stride oscillation). If the resulting curve looks noisier than useful, fit a smoothing filter (e.g. Savitzky-Golay) to the position trace and differentiate that, rather than differentiating raw positions directly. Worth trying only if the simple version proves too rough — not a default.

## 7. Technical Notes (geometry & performance)

**Parallax/perspective — verified, not a concern for this setup.** For a rectilinear lens positioned perpendicular to the midpoint of a straight track, the pixel-to-real-world-distance mapping is provably linear across the *entire* frame — start, middle, and finish all convert at the same meters-per-pixel rate. This was checked both analytically (pinhole camera projection) and numerically. No geometric correction is needed for along-track position, and camera height turns out to be irrelevant to this calculation entirely.

**Lens distortion — the actual practical concern, and a different thing from parallax.** Real camera lenses (especially wide-angle) introduce their own geometric distortion (typically barrel distortion) independent of the perspective geometry above. This is worth checking empirically, particularly if using an ultra-wide lens to fit a longer zone from a shorter distance. If it turns out to matter, OpenCV's standard camera calibration routine (checkerboard pattern → `cv2.calibrateCamera` → `cv2.undistort`) corrects it — a one-time per-lens calibration, not something needed per session.

**Rolling shutter.** Most phone sensors read out row-by-row rather than capturing a single global instant. At 240fps the per-frame readout window is short enough that this is likely negligible for along-track horizontal tracking, but noted for completeness.

## 8. Robustness

- **Occlusion / clutter:** other people or objects entering frame will occasionally produce spurious marker-colored blobs. Match the detected blob nearest to the *previous* frame's position rather than simply the largest blob in frame, to avoid jumping to a false match.
- **Brief tracking gaps** (e.g. marker rotating out of view during arm drive): tolerate via interpolation rather than failing the whole rep.
- **Camera stability is non-negotiable** — any movement during filming invalidates the fixed-pixel calibration entirely. Tripod only.

## 9. Architecture

- **Separate repository/project from the dashboard**, its own environment (`requirements.txt`/venv) — different dependency weight (OpenCV, potentially MediaPipe) and a different execution cadence (occasional batch runs after a filming session vs. the dashboard's always-on rerun-per-load model)
- **Integration is a data problem, not a code problem.** A rep's computed time gets entered into the existing Sprint Rep form (`timing_method: video240` already exists in the schema for this) — no coupling beyond that.
- **Velocity/acceleration curves** are a different shape of data (a time series per rep, not a scalar) and don't obviously belong on the daily dashboard. Default plan: keep them as saved plots/exports within the video project itself, as an occasional deep-dive artifact rather than a daily-check item. If that changes, the clean version is a small, well-defined per-rep export file (CSV/JSON keyed by `session_id`/`rep_no`) that the dashboard optionally reads — still no shared code.

## 10. Prior Art

- `sprint_timer.py` / `pick_coordinates.py` — an earlier first-pass implementation (frame-differencing for start, HSV color-marker tracking for finish). Uses a forward-only peak-then-sustained-confirmation check for start detection rather than the backtrace approach now preferred (§5.1) — worth rewriting with the improved algorithm rather than extending as-is.
- Kinovea — the interim manual/semi-manual tool, and a useful ground-truth reference for validating this pipeline's outputs during development.

## 11. Open Questions

- Exact thresholds (accumulated-shift distance, confirmation window length) will need tuning against real footage, not just synthetic tests
- Whether lens distortion correction actually turns out to matter in practice, or is negligible enough to skip
- Whether velocity/acceleration curves ever get surfaced on the dashboard, or stay a video-project-only artifact
- Timeline/priority relative to other things in flight (Garmin auto-pull, adherence tracking, etc. from the dashboard roadmap)
