import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import cv2
import numpy as np


class DebugStreamServer:
    def __init__(self, port=5001):
        self._lock = threading.Lock()
        self._jpeg = None
        self._port = port
        self._server = None
        self._thread = None

    def start(self):
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header(
                    "Content-Type", "multipart/x-mixed-replace; boundary=frame"
                )
                self.end_headers()
                try:
                    while True:
                        with parent._lock:
                            jpg = parent._jpeg
                        if jpg is not None:
                            self.wfile.write(
                                b"--frame\r\n"
                                b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                            )
                        threading.Event().wait(0.05)  # ~20 FPS cap
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, format, *args):
                pass  # silence HTTP access logs

        self._server = ThreadingHTTPServer(("0.0.0.0", self._port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def update(self, debug_frame, mask=None):
        """Encode debug frame (and optional ROI mask stacked below it) to JPEG."""
        if mask is not None:
            mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            view = np.vstack([debug_frame, mask_bgr])
        else:
            view = debug_frame

        ok, buf = cv2.imencode(".jpg", view, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        if ok:
            with self._lock:
                self._jpeg = buf.tobytes()

    def stop(self):
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None