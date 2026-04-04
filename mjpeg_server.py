"""MJPEG camera server — runs on the Raspberry Pi (onboard the drone).

Latency improvement over the original:
- A dedicated background thread reads frames from the camera as fast as the
  hardware allows and always keeps the single most-recent frame ready.
- The Flask route reads that pre-captured frame on demand, so an HTTP client
  that is slow to consume frames never blocks the camera read loop.
- A threading.Condition wakes the HTTP generator the instant a new frame
  lands instead of sleeping in a poll loop.
"""

import threading
import cv2
from flask import Flask, Response

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Camera setup
# ---------------------------------------------------------------------------

_camera = cv2.VideoCapture(0)
_camera.set(cv2.CAP_PROP_FPS, 60)
_camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
_camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# ---------------------------------------------------------------------------
# Background capture state
# ---------------------------------------------------------------------------

# The latest encoded JPEG frame, shared between the capture thread and
# all Flask streaming threads.  Protected by _frame_condition.
_latest_frame: bytes | None = None
_frame_condition = threading.Condition(threading.Lock())


def _capture_loop() -> None:
    """Runs in a daemon thread.  Reads frames as fast as the camera allows,
    encodes to JPEG, stores the result, and notifies any waiting clients.
    """
    global _latest_frame
    while True:
        success, frame = _camera.read()
        if not success:
            # Camera read failed — pause briefly before retrying.
            import time; time.sleep(0.05)
            continue

        ret, buffer = cv2.imencode(
            ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80]
        )
        if not ret:
            continue

        frame_bytes = buffer.tobytes()

        # Publish the new frame and wake all waiting HTTP generator threads.
        with _frame_condition:
            _latest_frame = frame_bytes
            _frame_condition.notify_all()


# Start the background capture thread immediately on import.
_capture_thread = threading.Thread(target=_capture_loop, name="camera-capture", daemon=True)
_capture_thread.start()

# ---------------------------------------------------------------------------
# Flask route
# ---------------------------------------------------------------------------

def _generate_frames():
    """Generator that yields MJPEG boundary frames.  Waits on the Condition
    for a new frame rather than busy-polling.
    """
    last_seen: bytes | None = None
    while True:
        with _frame_condition:
            # Block until the capture thread signals a frame we haven't
            # seen yet.  The 1-second timeout is a safety net so this
            # generator can notice if the camera stops producing frames.
            _frame_condition.wait_for(
                lambda: _latest_frame is not last_seen,
                timeout=1.0,
            )
            frame = _latest_frame

        if frame is None or frame is last_seen:
            continue

        last_seen = frame
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + frame
            + b"\r\n"
        )


@app.route("/stream.mjpeg")
def stream():
    return Response(
        _generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, threaded=True)
