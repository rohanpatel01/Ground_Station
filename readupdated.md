# Ground station updates (Joey branch)

This note summarizes changes aimed at **lower end-to-end viewer latency** and related cleanup for the Duckie Drone ground station (`yolo_sam.py` and launch tooling).

## 1. Decoupled video from inference (largest impact)

**Before:** A single loop processed each camera frame in order: decode → YOLO → SAM2 → draw → encode. Slow inference directly delayed every frame shown in the browser.

**After:** Two threads:

- **Capture thread** continuously pulls MJPEG frames, overlays the **most recently completed** detections, and updates the stream. It does not wait for a full YOLO/SAM2 pass on that same frame.
- **Inference thread** runs YOLO and optional SAM2 on a copy of the latest frame at the configured inference rate (`--inference-fps`).

The live video stays close to **camera / pull rate**; bounding boxes and masks may update slightly after the image (acceptable for real-time monitoring).

## 2. Faster inference options

- **`--yolo-imgsz`** — Smaller values (e.g. 416, 320) reduce compute per frame vs the default 640.
- **`--yolo-half`** — Uses FP16 on CUDA when available.
- **`torch.inference_mode()`** — Wraps YOLO prediction and SAM2 propagation to avoid autograd overhead.
- **SAM2 temp JPEGs** — Quality for frames written for SAM2 was lowered slightly (e.g. 95 → 85) to reduce disk I/O during tracking.

## 3. `launch.sh`

- Added a proper shebang.
- Fixed line continuations (space after `\` where needed).
- Includes **`--yolo-imgsz 416`** as a practical default for speed (still uses **`--disable-sam2`** if SAM2 is too heavy for your machine).

## 4. Repository / remote

- Removed the old **`origin`** remote that pointed at another teammate’s GitHub repo so this copy is not treated as a direct clone of that upstream. Add your own `origin` when you have a team remote:

  `git remote add origin <your-repo-url>`

## 5. Intentionally not in tree (reverted)

- **Fisheye undistortion** (`--fisheye-calib`, OpenCV, etc.) was added briefly to align with the Test & Evaluation Report, then **removed** after the team tuned the camera pipeline elsewhere—no fisheye handling in `yolo_sam.py` now.

---

## 6. SAM2 frame I/O moved to RAM (`/dev/shm`) — `yolo_sam.py`

**Before:** `Sam2VideoRefiner._track_latest_mask()` wrote the entire frame window to a regular `tempfile.TemporaryDirectory` on every SAM2 call, hitting physical disk at the full inference rate.

**After:** A module-level constant `_SAM2_TMPFS_DIR` resolves to `/dev/shm` on Linux (RAM-backed tmpfs) and falls back to the OS default on macOS/Windows. `TemporaryDirectory` is created with `dir=_SAM2_TMPFS_DIR`, so all SAM2 frame I/O stays in memory.

**Impact:** Eliminates physical disk writes during SAM2 tracking. Most noticeable on the Raspberry Pi where disk I/O is the primary SAM2 bottleneck.

## 7. MJPEG viewer latency — `threading.Condition` replaces sleep poll — `yolo_sam.py`

**Before:** `mjpeg_generator()` called `time.sleep(0.02)` in a loop waiting for a new frame — up to 20 ms of added latency per frame displayed in the browser.

**After:** A `threading.Condition` (`_jpeg_condition`) connects the capture thread to all MJPEG client threads. The capture thread calls `notify_all()` the instant a new annotated frame is encoded; each client thread unblocks immediately with zero sleep.

**Files changed:** `StreamProcessor.__init__`, `_run_capture_loop`, `mjpeg_generator`, `get_latest_jpeg`.

## 8. `mjpeg_server.py` — decoupled camera capture from HTTP serving

**Before:** `generate_frames()` read from the camera and wrote to the HTTP response in the same call stack. A slow client stalled camera reads; Flask's threaded mode meant multiple clients could race on the same `VideoCapture`.

**After:** A daemon thread (`_capture_loop`) reads frames from the camera continuously and publishes them via the same `Condition` pattern as `yolo_sam.py`. The Flask route's `_generate_frames()` generator waits on the Condition and always serves the freshest available frame, independent of how fast any individual client consumes it.

---

## 9. Filter detections to target class only — `yolo_sam.py`

**Before:** YOLO detections for all classes (backpacks, chairs, TVs, etc.) were passed through to SAM2 and drawn on the output stream. Only the color differed between target and non-target detections.

**After:** A single filter line in `_run_inference_loop` drops every detection whose label does not match `target_class` immediately after YOLO runs, before SAM2 or the drawing step sees them:

```python
detections = [d for d in detections if d.label == self.target_class]
```

The `--target-class` CLI argument (default: `"person"`) controls which class is kept, so this can be changed without touching the code.

**Impact:** SAM2 only tracks people; no bounding boxes or masks are drawn on incidental objects in the scene.

---

### Suggested commit message

```
fix(ground-station): reduce end-to-end latency and filter non-person detections

- Route SAM2 temp frame I/O through /dev/shm (RAM tmpfs on Linux) to
  eliminate physical disk writes on every SAM2 tracking call.
- Replace time.sleep(0.02) poll in mjpeg_generator with a
  threading.Condition so MJPEG clients unblock immediately when a new
  annotated frame is ready instead of waiting up to 20 ms.
- Rewrite mjpeg_server.py: dedicated daemon thread owns the camera read
  loop; Flask route reads the latest pre-captured frame via Condition,
  decoupling client download speed from camera capture rate.
- Filter YOLO detections to target class only (default: person) before
  SAM2 and drawing — eliminates bounding boxes on backpacks, chairs, TVs,
  and other incidental objects.
```

---

*For questions or follow-ups, coordinate with the embedded-rover / ground-station owners.*
