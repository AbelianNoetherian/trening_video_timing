"""Pose-estimation backends. The default uses RTMLib (YOLOX person detector + RTMPose Halpe26)."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from sprintkit.context import ModelConfig


class PoseBackend(Protocol):
    name: str

    def detect(self, img: np.ndarray) -> np.ndarray:
        """Person boxes as (N, 5) array of x1, y1, x2, y2, score."""

    def estimate(self, img: np.ndarray, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Keypoints (N, 26, 2) in pixels and scores (N, 26) for each box."""


def _person_yolox_class():
    from rtmlib import YOLOX

    class PersonYOLOX(YOLOX):
        """YOLOX that keeps scores and only the person class, for both COCO (80-class) raw exports and
        the single-class end-to-end (NMS-included) HumanArt exports used by rtmlib."""

        def postprocess(self, outputs, ratio=1.0):
            outputs = np.asarray(outputs)
            if outputs.ndim == 2:
                outputs = outputs[None]
            if outputs.shape[-1] == 5:  # end-to-end export with NMS: x1, y1, x2, y2, score
                boxes = outputs[0, :, :4] / ratio
                scores = outputs[0, :, 4]
            else:
                strides = [8, 16, 32]
                h_in, w_in = self.model_input_size[0], self.model_input_size[1]
                grids, expanded = [], []
                for stride in strides:
                    xv, yv = np.meshgrid(np.arange(w_in // stride), np.arange(h_in // stride))
                    grid = np.stack((xv, yv), 2).reshape(1, -1, 2)
                    grids.append(grid)
                    expanded.append(np.full((*grid.shape[:2], 1), stride))
                grids = np.concatenate(grids, 1)
                expanded = np.concatenate(expanded, 1)
                pred = outputs.astype(np.float64).copy()
                pred[..., :2] = (pred[..., :2] + grids) * expanded
                pred[..., 2:4] = np.exp(pred[..., 2:4]) * expanded
                pred = pred[0]
                cx, cy, w, h = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
                boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1) / ratio
                scores = pred[:, 4] * pred[:, 5]  # objectness x person-class probability
            keep = scores >= self.score_thr
            boxes, scores = boxes[keep], scores[keep]
            if len(boxes) == 0:
                return np.zeros((0, 5))
            xywh = np.column_stack([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]])
            idx = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), self.score_thr, self.nms_thr)
            idx = np.asarray(idx, dtype=int).reshape(-1)
            return np.column_stack([boxes[idx], scores[idx]])

    return PersonYOLOX


class RtmlibBackend:
    """YOLOX + RTMPose (Halpe26: body + heels/toes). Models are downloaded and cached by rtmlib on first use,
    or loaded from local paths given in ModelConfig."""

    def __init__(self, cfg: ModelConfig | None = None):
        from rtmlib import BodyWithFeet, RTMPose

        cfg = cfg or ModelConfig()
        mode = BodyWithFeet.MODE[cfg.quality]
        det = cfg.det_model or mode["det"]
        det_size = tuple(cfg.det_input_size or mode["det_input_size"])
        pose = cfg.pose_model or mode["pose"]
        pose_size = tuple(cfg.pose_input_size or mode["pose_input_size"])
        self.detector = _person_yolox_class()(
            det, model_input_size=det_size, score_thr=0.25, backend="onnxruntime", device=cfg.device
        )
        self.pose_model = RTMPose(pose, model_input_size=pose_size, backend="onnxruntime", device=cfg.device)
        self.name = f"{Path(str(det)).stem}|{Path(str(pose)).stem}"

    def detect(self, img: np.ndarray) -> np.ndarray:
        return np.asarray(self.detector(img), dtype=np.float64).reshape(-1, 5)

    def estimate(self, img: np.ndarray, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        kpts, scores = self.pose_model(img, bboxes=[list(map(float, b[:4])) for b in boxes])
        return np.asarray(kpts, dtype=np.float64), np.asarray(scores, dtype=np.float64)
