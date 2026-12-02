"""
BFMC headless lane detector for live 512x270 serialCamera frames.
"""
from collections import deque

import cv2
import numpy as np

FRAME_WIDTH = 512
FRAME_HEIGHT = 270
MAX_STEER = 250

LINE_COLORS = {"SOLID": (0, 255, 0), "DASHED": (0, 200, 255)}
GRAY = (150, 150, 150)


class LaneDetector:
    def __init__(self):
        self.roi_top = 150
        self.roi_bottom = 260
        self.white_thresh = 180
        self.kp = 1.6
        self.lane_half_width = 140
        self.min_pixels = 15
        self.smooth = 0.2
        self.last_steer = 0

        self.band = 12
        self.history_len = 12
        self.solid_min_cov = 0.75
        self.none_max_cov = 0.12
        self.history = {
            "left": deque(maxlen=self.history_len),
            "right": deque(maxlen=self.history_len),
        }

        self.cross_ratio = 0.5
        self.cross_min_rows = 4
        self.cross_frames = 0

        self._morph_kernel = np.ones((3, 3), np.uint8)
        self.info = {"left": "...", "right": "...", "crossroad": False}

    def reset(self):
        """Clear stale state when entering/exiting AUTO mode."""
        self.last_steer = 0
        self.cross_frames = 0
        self.history["left"].clear()
        self.history["right"].clear()
        self.info = {"left": "...", "right": "...", "crossroad": False}

    def _preprocess(self, frame):
        if frame.shape[1] != FRAME_WIDTH or frame.shape[0] != FRAME_HEIGHT:
            resized = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
        else:
            resized = frame

        top, bottom = sorted((self.roi_top, self.roi_bottom))
        bottom = max(bottom, top + 5)
        roi = resized[top:bottom, :]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, mask = cv2.threshold(blur, self.white_thresh, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._morph_kernel)
        return resized, mask, top, bottom

    def _detect_crossroad(self, mask):
        w = mask.shape[1]
        row_counts = np.sum(mask > 0, axis=1)
        wide_rows = int(np.sum(row_counts > self.cross_ratio * w))
        if wide_rows >= self.cross_min_rows:
            self.cross_frames = min(self.cross_frames + 1, 6)
        else:
            self.cross_frames = max(self.cross_frames - 1, 0)
        return self.cross_frames >= 3

    def _strip_coverage(self, mask, x):
        x0 = max(x - self.band, 0)
        x1 = min(x + self.band + 1, mask.shape[1])
        rows_with_white = np.any(mask[:, x0:x1] > 0, axis=1)
        return float(rows_with_white.mean())

    def _line_type(self, side):
        cov = np.array(self.history[side])
        if len(cov) < 6:
            return "..."
        if cov.mean() < self.none_max_cov:
            return "NONE"
        if np.percentile(cov, 10) >= self.solid_min_cov:
            return "SOLID"
        return "DASHED"

    def compute_steering(self, frame, return_debug=False):
        """
        Returns int in [-250, 250] (negative = left, positive = right).
        Set return_debug=True only if streaming an annotated debug frame.
        """
        resized, mask, top, bottom = self._preprocess(frame)
        _, w = mask.shape
        mid_x = w // 2

        crossroad = self._detect_crossroad(mask)

        histogram = np.sum(mask > 0, axis=0)
        left_hist, right_hist = histogram[:mid_x], histogram[mid_x:]
        left_x = int(np.argmax(left_hist)) if left_hist.max() > self.min_pixels else None
        right_x = (
            int(np.argmax(right_hist)) + mid_x
            if right_hist.max() > self.min_pixels
            else None
        )

        if crossroad:
            left_x = right_x = None
        else:
            for side, x in (("left", left_x), ("right", right_x)):
                cov = self._strip_coverage(mask, x) if x is not None else 0.0
                self.history[side].append(cov)

        self.info = {
            "left": self._line_type("left"),
            "right": self._line_type("right"),
            "crossroad": crossroad,
        }

        if left_x is not None and right_x is not None:
            lane_center = (left_x + right_x) // 2
        elif left_x is not None:
            lane_center = left_x + self.lane_half_width
        elif right_x is not None:
            lane_center = right_x - self.lane_half_width
        else:
            lane_center = None

        if lane_center is None:
            steer, error = self.last_steer, 0
        else:
            error = lane_center - mid_x
            raw = float(np.clip(error * self.kp, -MAX_STEER, MAX_STEER))
            steer = int(self.smooth * self.last_steer + (1 - self.smooth) * raw)
            self.last_steer = steer

        if not return_debug:
            return steer

        debug = resized.copy()
        roi_color = (0, 0, 255) if crossroad else (255, 255, 0)
        cv2.rectangle(debug, (0, top), (w - 1, bottom), roi_color, 1)
        y_vis = (top + bottom) // 2

        for side, x in (("left", left_x), ("right", right_x)):
            if x is None:
                continue
            kind = self.info[side]
            color = LINE_COLORS.get(kind, GRAY)
            cv2.circle(debug, (x, y_vis), 6, color, -1)
            cv2.putText(
                debug,
                kind,
                (max(x - 25, 0), y_vis - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
            )

        if lane_center is not None:
            cv2.circle(debug, (lane_center, y_vis), 6, (0, 0, 255), -1)
            cv2.line(debug, (mid_x, bottom), (lane_center, y_vis), (0, 0, 255), 2)

        cv2.putText(
            debug,
            f"Steer: {steer:+d} | Err: {error:+d}px",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )
        return steer, debug, mask