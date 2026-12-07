"""
pick_coordinates.py - Click on a video frame to read off pixel coordinates,
for filling in --start-roi and --finish-line-x in sprint_timer.py.

Usage:
    python pick_coordinates.py video.mp4 --frame 0

Click twice to define a start ROI (top-left, then bottom-right corner), or
once to read the finish-line x-coordinate. Coordinates print to the console
as you click. Press any key to close the window.

Requires: opencv-python
"""

import argparse
from pathlib import Path

import cv2


def on_click(event, x, y, flags, param) -> None:
    if event == cv2.EVENT_LBUTTONDOWN:
        print(f"x={x}, y={y}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--frame", type=int, default=0, help="Frame number to display.")
    args = parser.parse_args()

    cap = cv2.VideoCapture(str(args.video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not read frame {args.frame} from {args.video}")

    window_name = "Click to read pixel coordinates"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, on_click)
    cv2.imshow(window_name, frame)
    print(
        "Click anywhere on the frame - coordinates print here. Press any key to quit."
    )
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
