import time
from src.templates.threadwithstop import ThreadWithStop
from src.utils.messages.allMessages import (
    SteerMotor,
    SpeedMotor,
    StateChange,
    serialCamera,
)
from src.utils.messages.messageHandlerSender import messageHandlerSender
from src.utils.messages.messageHandlerSubscriber import messageHandlerSubscriber
from src.utils.logConfig import get_logger
from src.utils.sharedFrameBuffer import SharedFrameReader
from src.autonomy.laneDetector import LaneDetector
from src.autonomy.debugStream import DebugStreamServer

ENABLE_DEBUG_STREAM = True  # Set False on race day for zero overhead
# Set to 0 for bench-testing steering first; bump to 10-15 for live track runs
TEST_SPEED = 10
# Max steering change (in tenths of a degree) allowed per camera frame
MAX_STEER_STEP = 25


class threadAutonomy(ThreadWithStop):
    def __init__(self, queuesList, debugging=False):
        super().__init__(pause=0.01)
        self.queuesList = queuesList
        self.debugging = debugging
        self.logger = get_logger("Autonomy")

        self.CROSSWALK_CREEP_CM = 4.0      # Roll forward after detection to close blind spot
        self.CROSSWALK_STOP_SEC = 3.0      # How long to wait at the stop line
        self.CROSSWALK_COOLDOWN_SEC = 4.5  # Ignore crosswalk while driving over it
        self.stop_at = 0.0
        self.stop_until = 0.0
        self.crosswalk_cooldown_until = 0.0

        self.lane_detector = LaneDetector()
        self.frame_reader = None

        self.debug_stream = DebugStreamServer(port=5001) if ENABLE_DEBUG_STREAM else None
        if self.debug_stream is not None:
            self.debug_stream.start()
        # Senders for steering (-250..+250) and speed
        self.steerSender = messageHandlerSender(self.queuesList, SteerMotor)
        self.speedSender = messageHandlerSender(self.queuesList, SpeedMotor)

        # Subscribe to StateChange and low-res camera stream (512x270 BGR)
        self.stateSubscriber = messageHandlerSubscriber(
            self.queuesList, StateChange, "lastOnly", True
        )
        self.serialCameraSubscriber = messageHandlerSubscriber(
            self.queuesList, serialCamera, "lastOnly", True
        )

        self.auto_active = False
        self.current_angle = 0

    def _check_auto_mode(self):
        """Poll StateChange and return whether AUTO mode is active."""
        state_msg = self.stateSubscriber.receive()
        if state_msg is not None:
            was_active = self.auto_active
            self.auto_active = str(state_msg).upper() == "AUTO"
            if was_active and not self.auto_active:
                self._stop_car()
                self.lane_detector.reset()
                self.stop_until = 0.0
                self.stop_at = 0.0
                self.crosswalk_cooldown_until = 0.0
                self.logger.info("Exited AUTO mode: car stopped & detector reset.")
            elif not was_active and self.auto_active:
                self.lane_detector.reset()
                self.stop_until = 0.0
                self.stop_at = 0.0
                self.crosswalk_cooldown_until = 0.0
                self.logger.info("Entered AUTO mode.")

        return self.auto_active

    def _stop_car(self):
        """Zero out speed and steering."""
        self.current_angle = 0
        self.speedSender.send("0")
        self.steerSender.send("0")

    def _step_steer(self, target_angle):
        """Non-blocking steering ramp: moves toward target_angle by at most MAX_STEER_STEP."""
        diff = target_angle - self.current_angle
        if abs(diff) <= MAX_STEER_STEP:
            self.current_angle = target_angle
        else:
            self.current_angle += MAX_STEER_STEP if diff > 0 else -MAX_STEER_STEP

        self.steerSender.send(str(int(self.current_angle)))

    def thread_work(self):
        if not self._check_auto_mode():
            time.sleep(0.05)
            return

        cam_meta = self.serialCameraSubscriber.receive()
        if cam_meta is None:
            return

        try:
            if self.frame_reader is None:
                self.frame_reader = SharedFrameReader(
                    name=cam_meta["shm"],
                    shape=tuple(cam_meta["shape"]),
                )

            result = self.frame_reader.readLatest()
            frame = result[0] if isinstance(result, tuple) else result
            if frame is None:
                return

            if self.debug_stream is not None:
                target_steer, debug_view, mask = self.lane_detector.compute_steering(
                    frame, return_debug=True
                )
                self.debug_stream.update(debug_view, mask)
            else:
                target_steer = self.lane_detector.compute_steering(frame)

            now = time.monotonic()

            # Schedule a stop after creeping forward to close the bumper blind spot
            if (
                self.lane_detector.info["crossroad"]
                and self.stop_at == 0.0
                and now >= self.stop_until
                and now >= self.crosswalk_cooldown_until
            ):
                creep_sec = (
                    self.CROSSWALK_CREEP_CM / TEST_SPEED if TEST_SPEED > 0 else 0.0
                )
                self.stop_at = now + creep_sec

            if self.stop_at > 0.0 and now >= self.stop_at:
                self.stop_at = 0.0
                self.stop_until = now + self.CROSSWALK_STOP_SEC
                self.crosswalk_cooldown_until = (
                    self.stop_until + self.CROSSWALK_COOLDOWN_SEC
                )

            if now < self.stop_until:
                target_speed = 0
                target_steer = 0
            else:
                target_speed = TEST_SPEED

            self._step_steer(target_steer)
            self.speedSender.send(str(target_speed))

            if self.debugging:
                self.logger.info(
                    f"target={target_steer:+d} sent={self.current_angle:+d} "
                    f"L={self.lane_detector.info['left']} R={self.lane_detector.info['right']} "
                    f"cross={self.lane_detector.info['crossroad']}"
                )
        except Exception:
            self.logger.exception("Autonomy frame processing failed")

    def stop(self):
        self._stop_car()
        if self.frame_reader is not None:
            try:
                self.frame_reader.close()
            except Exception:
                pass
            self.frame_reader = None
        if self.debug_stream is not None:
            self.debug_stream.stop()
        super().stop()