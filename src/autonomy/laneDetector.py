"""
BFMC headless lane detector (v3):
Bird's-eye IPM warp + bottom-up sliding windows + degree-2 polynomial steering.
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
        # Calibrated Bird's-eye warp (IPM) trapezoid on 512x270 frame
        self.warp_top_y = 110
        self.warp_bot_y = 240
        self.warp_top_margin = 175
        self.warp_bot_margin = 20
        self.warp_dst_margin = 110
        self._build_warp_matrix()

        # Thresholding
        self.white_thresh = 210
        self._morph_kernel = np.ones((3, 3), np.uint8)

        # Sliding window parameters (in 512x270 warped space)
        self.n_windows = 9
        self.win_margin = 40      # Half-width of each search box (80px wide)
        self.win_minpix = 15      # Min white pixels to recenter next window
        self.lane_width = 190.0   # Measured from your calibrated straight view
        self.min_lane_width = 120

        # Steering control (lateral offset + heading slope)
        self.y_look = 205         # Lookahead row in warped view (0=far, 270=car)
        self.kp = 2.6             # Lateral offset gain
        self.kd_heading = 80.0    # Heading/curve-anticipation gain
        self.k_outside = 15000.0      # How strongly curvature pushes the target outward
        self.max_outside_shift = 18.0 # Max outward shift in px (keeps outside wheels safe)
        self.smooth = 0.2
        self.last_steer = 0

        # Line type classification (row coverage inside the tracked windows)
        self.history_len = 10
        self.solid_min_cov = 0.72
        self.none_max_cov = 0.08
        self.history = {
            "left": deque(maxlen=self.history_len),
            "right": deque(maxlen=self.history_len),
        }

        # Crossroad / stop-line detection inside warped lane corridor
        self.cross_ratio = 0.55
        self.cross_frames = 0

        self.info = {"left": "...", "right": "...", "crossroad": False}

    def _build_warp_matrix(self):
        w, h = FRAME_WIDTH, FRAME_HEIGHT
        self.warp_src = np.float32([
            [self.warp_top_margin, self.warp_top_y],
            [w - self.warp_top_margin, self.warp_top_y],
            [w - self.warp_bot_margin, self.warp_bot_y],
            [self.warp_bot_margin, self.warp_bot_y],
        ])
        self.warp_dst = np.float32([
            [self.warp_dst_margin, 0],
            [w - self.warp_dst_margin, 0],
            [w - self.warp_dst_margin, h],
            [self.warp_dst_margin, h],
        ])
        self.M = cv2.getPerspectiveTransform(self.warp_src, self.warp_dst)

    def reset(self):
        """Clear stale state when entering/exiting AUTO mode."""
        self.last_steer = 0
        self.cross_frames = 0
        self.history["left"].clear()
        self.history["right"].clear()
        self.info = {"left": "...", "right": "...", "crossroad": False}

    def _warp_mask(self, frame):
        if frame.shape[1] != FRAME_WIDTH or frame.shape[0] != FRAME_HEIGHT:
            resized = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
        else:
            resized = frame

        warped = cv2.warpPerspective(resized, self.M, (FRAME_WIDTH, FRAME_HEIGHT))
        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, mask = cv2.threshold(blur, self.white_thresh, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._morph_kernel)
        return resized, mask

    def _detect_crossroad(self, mask):
            corridor = mask[FRAME_HEIGHT - 45 :, self.warp_dst_margin : FRAME_WIDTH - self.warp_dst_margin]
            band = corridor > 0
            col_cov = np.any(band, axis=0).mean()
            fill_ratio = band.mean()
            detected = (col_cov > self.cross_ratio) and (fill_ratio > 0.14)

            if detected:
                self.cross_frames = min(self.cross_frames + 1, 6)
            else:
                self.cross_frames = max(self.cross_frames - 1, 0)
            return self.cross_frames >= 3

    def _track_lane_windows(self, mask, start_x, nz_y, nz_x):
        """Follow a single lane line from bottom to top using sliding windows."""
        h, w = mask.shape
        win_h = h // self.n_windows
        cur_x = start_x
        lane_inds = []
        boxes = []

        for win in range(self.n_windows):
            y_low = h - (win + 1) * win_h
            y_high = h - win * win_h
            x_low = max(cur_x - self.win_margin, 0)
            x_high = min(cur_x + self.win_margin, w - 1)
            boxes.append((x_low, y_low, x_high, y_high))

            good = (
                (nz_y >= y_low)
                & (nz_y < y_high)
                & (nz_x >= x_low)
                & (nz_x < x_high)
            )
            inds = np.nonzero(good)[0]
            lane_inds.append(inds)

            if len(inds) >= self.win_minpix:
                cur_x = int(nz_x[inds].mean())

        all_inds = np.concatenate(lane_inds) if lane_inds else np.array([], dtype=np.int64)
        return nz_x[all_inds], nz_y[all_inds], boxes

    def _fit_poly(self, xs, ys):
        """Fit degree-2 curve if vertical span is sufficient, else safe degree-1."""
        if len(ys) < 20:
            return None
        y_span = int(ys.max() - ys.min())
        if y_span >= 80 and len(ys) >= 40:
            return np.polyfit(ys, xs, 2)
        m, b = np.polyfit(ys, xs, 1)
        return np.array([0.0, m, b], dtype=np.float64)

    def _line_type(self, side):
        cov = np.array(self.history[side])
        if len(cov) < 5:
            return "..."
        if cov.mean() < self.none_max_cov:
            return "NONE"
        if np.percentile(cov, 15) >= self.solid_min_cov:
            return "SOLID"
        return "DASHED"

    def compute_steering(self, frame, return_debug=False):
        """
        Returns int in [-250, 250] (negative = left, positive = right).
        When return_debug=True, returns (steer, stacked_bgr_debug, None).
        """
        resized, mask = self._warp_mask(frame)
        h, w = mask.shape
        mid_x = w // 2

        crossroad = self._detect_crossroad(mask)

        # Find lane starting bases in the bottom half of the warped mask
# 15px-wide horizontal sum so diagonal dashes always produce a strong peak
        raw_hist = np.sum(mask[h // 2 :, :] > 0, axis=0).astype(np.float32)
        bottom_hist = np.convolve(raw_hist, np.ones(15, dtype=np.float32), mode="same")
        left_hist = bottom_hist[:mid_x]
        right_hist = bottom_hist[mid_x:]

        base_thresh = 45.0  # Total white pixels in a 15px-wide strip of the bottom half
        left_base = int(np.argmax(left_hist)) if left_hist.max() >= base_thresh else None
        right_base = (
            int(np.argmax(right_hist)) + mid_x
            if right_hist.max() >= base_thresh
            else None
        )

        # Reject double-detection if one curving line crosses the center
        if left_base is not None and right_base is not None:
            if (right_base - left_base) < self.min_lane_width:
                if self.last_steer >= 0:
                    right_base = None
                else:
                    left_base = None

        nz_y, nz_x = mask.nonzero()
        left_fit = right_fit = None
        left_boxes, right_boxes = [], []
        left_cov = right_cov = 0.0

        if not crossroad:
            if left_base is not None:
                lx, ly, left_boxes = self._track_lane_windows(mask, left_base, nz_y, nz_x)
                left_fit = self._fit_poly(lx, ly)
                left_cov = len(np.unique(ly)) / float(h) if len(ly) > 0 else 0.0

            if right_base is not None:
                rx, ry, right_boxes = self._track_lane_windows(mask, right_base, nz_y, nz_x)
                right_fit = self._fit_poly(rx, ry)
                right_cov = len(np.unique(ry)) / float(h) if len(ry) > 0 else 0.0

            self.history["left"].append(left_cov)
            self.history["right"].append(right_cov)

        self.info = {
            "left": self._line_type("left"),
            "right": self._line_type("right"),
            "crossroad": crossroad,
        }

        # Build centerline polynomial (with parallel-lane fallback)
        center_fit = None
        y_l = float(self.y_look)

        if left_fit is not None and right_fit is not None:
            center_fit = 0.5 * (left_fit + right_fit)
            slope = 2.0 * center_fit[0] * y_l + center_fit[1]
            # Only calibrate lane_width on straight sections so curves don't stretch it
            if abs(slope) < 0.2:
                y_bot = h - 30
                measured_w = np.polyval(right_fit, y_bot) - np.polyval(left_fit, y_bot)
                if self.min_lane_width <= measured_w <= 260:
                    self.lane_width = 0.9 * self.lane_width + 0.1 * measured_w
        elif left_fit is not None:
            slope = 2.0 * left_fit[0] * y_l + left_fit[1]
            horiz_half = 0.5 * self.lane_width * np.sqrt(1.0 + slope * slope)
            center_fit = left_fit.copy()
            center_fit[2] += horiz_half
        elif right_fit is not None:
            slope = 2.0 * right_fit[0] * y_l + right_fit[1]
            horiz_half = 0.5 * self.lane_width * np.sqrt(1.0 + slope * slope)
            center_fit = right_fit.copy()
            center_fit[2] -= horiz_half

        if center_fit is None:
            steer = 0 if crossroad else self.last_steer
            offset_err = 0.0
            heading_err = 0.0
            x_target = mid_x
        else:
            y_l = float(self.y_look)
            outside_shift = float(
                np.clip(
                    center_fit[0] * self.k_outside,
                    -self.max_outside_shift,
                    self.max_outside_shift,
                )
            )
            x_target = float(np.polyval(center_fit, y_l)) - outside_shift
            offset_err = x_target - mid_x
            heading_err = -(2.0 * center_fit[0] * y_l + center_fit[1])

            raw = float(
                np.clip(
                    offset_err * self.kp + heading_err * self.kd_heading,
                    -MAX_STEER,
                    MAX_STEER,
                )
            )
            steer = int(self.smooth * self.last_steer + (1.0 - self.smooth) * raw)
            self.last_steer = steer

        if not return_debug:
            return steer

        # --- Top view: raw camera + IPM trapezoid + telemetry ---
        top_view = resized.copy()
        pts = self.warp_src.astype(np.int32).reshape((-1, 1, 2))
        trap_color = (0, 0, 255) if crossroad else (255, 0, 255)
        cv2.polylines(top_view, [pts], isClosed=True, color=trap_color, thickness=2)

        cv2.putText(
            top_view,
            f"Steer:{steer:+d} | Off:{offset_err:+.0f}px | Hdg:{heading_err:+.2f}",
            (10, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )
        cv2.putText(
            top_view,
            f"L:{self.info['left']}  R:{self.info['right']}  W:{int(self.lane_width)}px",
            (10, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
        )
        if crossroad:
            cv2.putText(
                top_view,
                "CROSSROAD / STOP LINE",
                (10, 78),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 255),
                2,
            )

        # --- Bottom view: bird's-eye mask + sliding windows + fitted curves ---
        bot_view = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        cv2.line(bot_view, (mid_x, 0), (mid_x, h - 1), (70, 70, 70), 1)

        for x0, y0, x1, y1 in left_boxes:
            cv2.rectangle(bot_view, (x0, y0), (x1, y1), (0, 140, 180), 1)
        for x0, y0, x1, y1 in right_boxes:
            cv2.rectangle(bot_view, (x0, y0), (x1, y1), (0, 160, 0), 1)

        plot_y = np.linspace(0, h - 1, 40)
        for fit, color in (
            (left_fit, LINE_COLORS.get(self.info["left"], GRAY)),
            (right_fit, LINE_COLORS.get(self.info["right"], GRAY)),
            (center_fit, (0, 0, 255)),
        ):
            if fit is None:
                continue
            plot_x = np.clip(np.polyval(fit, plot_y), 0, w - 1)
            curve_pts = np.stack([plot_x, plot_y], axis=1).astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(bot_view, [curve_pts], isClosed=False, color=color, thickness=2)

        cv2.circle(bot_view, (int(np.clip(x_target, 0, w - 1)), self.y_look), 6, (0, 0, 255), -1)

        divider = np.full((2, w, 3), 180, dtype=np.uint8)
        stacked = np.vstack([top_view, divider, bot_view])
        return steer, stacked, None