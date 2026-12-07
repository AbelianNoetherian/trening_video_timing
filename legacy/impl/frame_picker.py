"""
frame_picker.py - Interactive frame stepping and pixel-coordinate picking
for a video file. Used to find, by eye:

  - the exact frame numbers of whole-second ticks on a filmed stopwatch,
    for the fps cross-check (calibration.py: fps_from_tick_frames)
  - the pixel x-coordinates of the start and finish lines on a reference
    frame, for the scale calibration (calibration.py: compute_scale)

Usage:
    python frame_picker.py video.mp4 [--frame N]

Controls:
    d           - next frame
    a           - previous frame
    D           - jump forward 10 frames
    A           - jump back 10 frames
    click       - print frame + pixel coordinates, mark the point on screen
    q / esc     - quit

Requires: opencv-python
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import cv2

WINDOW_NAME = "frame_picker  (d/a step, D/A jump 10, click for coords, q to quit)"


class FramePicker:
    def __init__(self, video_path: Path, start_frame: int = 0):
        self.cap = cv2.VideoCapture(str(video_path))
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.frame_idx = max(0, min(start_frame, self.total_frames - 1))
        self.last_click: Optional[tuple[int, int]] = None
        self.frame = None

    def seek(self, frame_idx: int) -> None:
        self.frame_idx = max(0, min(frame_idx, self.total_frames - 1))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.frame_idx)
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError(f"Could not read frame {self.frame_idx}")
        self.frame = frame
        print(f"frame {self.frame_idx}/{self.total_frames - 1}")

    def on_click(self, event, x, y, flags, param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self.last_click = (x, y)
            print(f"  -> click at frame={self.frame_idx}  x={x}  y={y}")

    def render(self):
        display = self.frame.copy()
        if self.last_click is not None:
            cv2.drawMarker(
                display, self.last_click, (0, 0, 255),
                markerType=cv2.MARKER_CROSS, markerSize=20, thickness=2,
            )
        label = f"frame {self.frame_idx}/{self.total_frames - 1}"
        cv2.putText(display, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        return display

    def run(self) -> None:
        cv2.namedWindow(WINDOW_NAME)
        cv2.setMouseCallback(WINDOW_NAME, self.on_click)
        self.seek(self.frame_idx)

        print("d=next  a=prev  D=jump+10  A=jump-10  click=coords  q/esc=quit")
        while True:
            cv2.imshow(WINDOW_NAME, self.render())
            key = cv2.waitKey(0) & 0xFF

            if key in (ord("q"), 27):
                break
            elif key == ord("d"):
                self.seek(self.frame_idx + 1)
            elif key == ord("a"):
                self.seek(self.frame_idx - 1)
            elif key == ord("D"):
                self.seek(self.frame_idx + 10)
            elif key == ord("A"):
                self.seek(self.frame_idx - 10)

        self.cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path)
    parser.add_argument("--frame", type=int, default=0, help="Frame to start on.")
    args = parser.parse_args()

    FramePicker(args.video, start_frame=args.frame).run()


if __name__ == "__main__":
    main()
