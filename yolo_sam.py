"""Duckie Drone live viewer using YOLOv8 + SAM2 video prediction.

Ground-station role: low-latency live feed from the Pi, YOLO (e.g. SFT weights via
--yolo-model), optional SAM2 masks. Telemetry to InfluxDB/Grafana is separate
(e.g. send_telemetry.py).

Pipeline:
1. Pull MJPEG frames from the Raspberry Pi camera stream.
2. Run YOLOv8 with Ultralytics to find an initial target box.
3. Seed SAM2's video predictor with that box and track/refine the mask.
4. Serve annotated frames locally as an MJPEG stream.
"""

from __future__ import annotations

import argparse
import io
import logging
from contextlib import nullcontext
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import numpy as np
import requests
from flask import Flask, Response
from PIL import Image, ImageColor, ImageDraw

try:
    import torch
except ImportError:  # pragma: no cover - handled at runtime
    torch = None

try:
    from ultralytics import YOLO as UltralyticsYOLO
except ImportError:  # pragma: no cover - handled at runtime
    UltralyticsYOLO = None

try:
    from sam2.build_sam import build_sam2_video_predictor
except ImportError:  # pragma: no cover - handled at runtime
    build_sam2_video_predictor = None

DEFAULT_SOURCE_URL = (
    "http://amelia.local:8080/stream?"
    "topic=/raspicam_node/image&quality=70&type=ros_compressed"
)
DEFAULT_SAM2_CONFIG = "configs/sam2/sam2_hiera_t.yaml"

# Use RAM-backed tmpfs for SAM2 frame I/O when available (Linux only).
# Eliminates physical disk writes on every SAM2 call; falls back to the OS
# default temp directory on macOS / Windows where /dev/shm does not exist.
_SAM2_TMPFS_DIR: Optional[str] = "/dev/shm" if Path("/dev/shm").exists() else None


@dataclass
class Detection:
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]
    mask: Optional[np.ndarray] = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-url", default=DEFAULT_SOURCE_URL, help="Remote MJPEG source URL.")
    parser.add_argument("--serve-host", default="0.0.0.0", help="Host interface for the local viewer.")
    parser.add_argument("--serve-port", type=int, default=8090, help="Port for the local MJPEG viewer.")
    parser.add_argument("--stream-timeout", type=float, default=10.0, help="HTTP timeout for the camera feed.")
    parser.add_argument("--source-fps", type=float, default=15.0, help="Target frame pull rate from the camera feed.")
    parser.add_argument("--inference-fps", type=float, default=5.0, help="Target model inference rate.")
    parser.add_argument("--jpeg-quality", type=int, default=85, help="JPEG quality for the local viewer stream.")
    parser.add_argument("--confidence-threshold", type=float, default=0.35, help="Minimum YOLO confidence.")
    parser.add_argument("--target-class", default="person", help="Class to track and highlight in green.")
    parser.add_argument("--max-detections", type=int, default=10, help="Maximum detections per frame.")

    parser.add_argument(
        "--yolo-model",
        default="models/yolov8n.pt",
        help="Ultralytics weights (.pt), e.g. aerial SFT export — training used high res; inference imgsz is separate.",
    )
    parser.add_argument(
        "--yolo-imgsz",
        type=int,
        default=640,
        help="YOLO inference image size (smaller = faster, e.g. 416 or 320).",
    )
    parser.add_argument(
        "--yolo-half",
        action="store_true",
        help="Use FP16 on CUDA for faster YOLO inference.",
    )
    parser.add_argument(
        "--sam2-config",
        default=DEFAULT_SAM2_CONFIG,
        help="SAM2 config name inside the installed package, such as configs/sam2/sam2_hiera_t.yaml.",
    )
    parser.add_argument("--sam2-checkpoint", default="models/sam2_hiera_tiny.pt", help="SAM2 checkpoint path.")
    parser.add_argument("--sam2-window-size", type=int, default=8, help="Number of recent frames to hand to SAM2.")
    parser.add_argument("--disable-sam2", action="store_true", help="Run YOLO boxes only.")

    return parser.parse_args()


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


class MJPEGStreamClient:
    def __init__(self, url: str, timeout: float) -> None:
        self.url = url
        self.timeout = timeout

    def frames(self) -> Iterable[Image.Image]:
        while True:
            try:
                logging.info("Connecting to source stream: %s", self.url)
                with requests.get(self.url, stream=True, timeout=self.timeout) as response:
                    response.raise_for_status()
                    yield from self._iter_jpegs(response)
            except requests.RequestException as exc:
                logging.warning("Stream connection error: %s", exc)
                time.sleep(2.0)

    def _iter_jpegs(self, response: requests.Response) -> Iterable[Image.Image]:
        buffer = bytearray()
        for chunk in response.iter_content(chunk_size=16 * 1024):
            if not chunk:
                continue
            buffer.extend(chunk)

            while True:
                start = buffer.find(b"\xff\xd8")
                end = buffer.find(b"\xff\xd9", start + 2 if start != -1 else 0)
                if start == -1 or end == -1:
                    if len(buffer) > 2_000_000:
                        buffer[:] = buffer[-256_000:]
                    break

                jpeg_bytes = bytes(buffer[start : end + 2])
                del buffer[: end + 2]

                try:
                    yield Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
                except Exception as exc:  # pragma: no cover - defensive parsing
                    logging.debug("Discarding malformed JPEG frame: %s", exc)


class YoloV8Detector:
    def __init__(
        self,
        model_path: str,
        confidence_threshold: float,
        max_detections: int,
        *,
        imgsz: int = 640,
        half: bool = False,
    ) -> None:
        if UltralyticsYOLO is None:
            raise ImportError("ultralytics is not installed. Install it to run YOLOv8 inference.")
        self.model = UltralyticsYOLO(model_path)
        self.confidence_threshold = confidence_threshold
        self.max_detections = max_detections
        self.imgsz = imgsz
        self.half = bool(half and torch is not None and torch.cuda.is_available())
        self.device = 0 if torch is not None and torch.cuda.is_available() else "cpu"

    def predict(self, image: Image.Image) -> List[Detection]:
        frame = np.asarray(image)
        infer_ctx = torch.inference_mode() if torch is not None else nullcontext()
        with infer_ctx:
            result = self.model.predict(
                source=frame,
                conf=self.confidence_threshold,
                max_det=self.max_detections,
                imgsz=self.imgsz,
                half=self.half,
                device=self.device,
                verbose=False,
            )[0]

        detections: List[Detection] = []
        for box in result.boxes:
            cls_id = int(box.cls.item())
            conf = float(box.conf.item())
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            detections.append(
                Detection(
                    label=result.names.get(cls_id, str(cls_id)),
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                )
            )
        return detections


def bbox_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    intersection = float((ix2 - ix1) * (iy2 - iy1))
    area_a = float(max(0, ax2 - ax1) * max(0, ay2 - ay1))
    area_b = float(max(0, bx2 - bx1) * max(0, by2 - by1))
    union = area_a + area_b - intersection
    return 0.0 if union <= 0 else intersection / union


def bbox_from_mask(mask: np.ndarray) -> Optional[tuple[int, int, int, int]]:
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


class Sam2VideoRefiner:
    def __init__(self, config_name: str, checkpoint_path: str, window_size: int, target_class: str) -> None:
        if build_sam2_video_predictor is None or torch is None:
            raise ImportError("sam2 is not installed. Install SAM2 dependencies to enable tracking.")

        checkpoint = Path(checkpoint_path)
        if not checkpoint.exists():
            raise FileNotFoundError(f"SAM2 checkpoint not found: {checkpoint}")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.predictor = build_sam2_video_predictor(config_name, str(checkpoint), device=device)
        self.window_size = max(2, window_size)
        self.target_class = target_class
        self.history: List[Image.Image] = []
        self.seed_frame_idx: Optional[int] = None
        self.seed_detection: Optional[Detection] = None
        self.object_id = 1

    def refine(self, image: Image.Image, detections: Sequence[Detection]) -> List[Detection]:
        self.history.append(image.copy())
        if len(self.history) > self.window_size:
            self.history.pop(0)
            if self.seed_frame_idx is not None:
                self.seed_frame_idx -= 1
                if self.seed_frame_idx < 0:
                    self.seed_frame_idx = None
                    self.seed_detection = None

        if self.seed_frame_idx is None:
            seed = self._pick_seed_detection(detections)
            if seed is None:
                return list(detections)
            self.seed_frame_idx = len(self.history) - 1
            self.seed_detection = seed

        tracked_mask = self._track_latest_mask()
        if tracked_mask is None:
            return list(detections)

        tracked_bbox = bbox_from_mask(tracked_mask)
        if tracked_bbox is None:
            return list(detections)

        return self._merge_tracked_mask(detections, tracked_bbox, tracked_mask)

    def _pick_seed_detection(self, detections: Sequence[Detection]) -> Optional[Detection]:
        target_detections = [d for d in detections if d.label == self.target_class]
        pool = target_detections if target_detections else list(detections)
        if not pool:
            return None
        return max(pool, key=lambda det: det.confidence)

    def _track_latest_mask(self) -> Optional[np.ndarray]:
        assert self.seed_frame_idx is not None
        assert self.seed_detection is not None

        infer_ctx = torch.inference_mode() if torch is not None else nullcontext()
        with infer_ctx:
            # Write to RAM-backed tmpfs (/dev/shm on Linux) to avoid physical
            # disk I/O on every SAM2 tracking call.
            with tempfile.TemporaryDirectory(prefix="sam2_frames_", dir=_SAM2_TMPFS_DIR) as temp_dir:
                for idx, frame in enumerate(self.history):
                    frame.save(Path(temp_dir) / f"{idx:05d}.jpg", format="JPEG", quality=85)

                state = self.predictor.init_state(temp_dir)
                self.predictor.add_new_points_or_box(
                    state,
                    frame_idx=self.seed_frame_idx,
                    obj_id=self.object_id,
                    box=np.array(self.seed_detection.bbox, dtype=np.float32),
                )

                latest_frame_idx = len(self.history) - 1
                latest_mask: Optional[np.ndarray] = None
                for frame_idx, obj_ids, masks in self.predictor.propagate_in_video(
                    state,
                    start_frame_idx=self.seed_frame_idx,
                ):
                    if frame_idx != latest_frame_idx:
                        continue
                    if len(obj_ids) == 0:
                        continue
                    mask_tensor = masks[0]
                    latest_mask = (mask_tensor > 0).detach().cpu().numpy().squeeze()
                    break

                self.predictor.reset_state(state)
                return latest_mask

    def _merge_tracked_mask(
        self,
        detections: Sequence[Detection],
        tracked_bbox: tuple[int, int, int, int],
        tracked_mask: np.ndarray,
    ) -> List[Detection]:
        if detections:
            best_match_idx = max(
                range(len(detections)),
                key=lambda idx: bbox_iou(detections[idx].bbox, tracked_bbox),
            )
            refined = list(detections)
            best = refined[best_match_idx]
            refined[best_match_idx] = Detection(
                label=best.label,
                confidence=best.confidence,
                bbox=tracked_bbox,
                mask=tracked_mask,
            )
            return refined

        confidence = self.seed_detection.confidence if self.seed_detection is not None else 1.0
        return [
            Detection(
                label=self.target_class,
                confidence=confidence,
                bbox=tracked_bbox,
                mask=tracked_mask,
            )
        ]


def overlay_mask(base: Image.Image, mask: np.ndarray, color: str, alpha: int = 90) -> Image.Image:
    rgba = base.convert("RGBA")
    overlay = Image.new("RGBA", rgba.size, (0, 0, 0, 0))
    color_rgb = ImageColor.getrgb(color)
    mask_image = Image.fromarray((mask.astype(np.uint8) * alpha), mode="L")
    color_layer = Image.new("RGBA", rgba.size, (*color_rgb, alpha))
    overlay.paste(color_layer, (0, 0), mask_image)
    return Image.alpha_composite(rgba, overlay)


def draw_detections(image: Image.Image, detections: Sequence[Detection], target_class: str) -> Image.Image:
    annotated = image.copy().convert("RGBA")
    for det in detections:
        color = "#22c55e" if det.label == target_class else "#f59e0b"
        if det.mask is not None:
            annotated = overlay_mask(annotated, det.mask, color)

    draw = ImageDraw.Draw(annotated)
    for det in detections:
        color = "#22c55e" if det.label == target_class else "#f59e0b"
        draw.rectangle(det.bbox, outline=color, width=3)
        draw.text((det.bbox[0] + 4, max(4, det.bbox[1] - 18)), f"{det.label} {det.confidence:.2f}", fill=color)

    draw.text((12, 12), f"detections: {len(detections)}", fill="white")
    return annotated.convert("RGB")


def encode_jpeg(image: Image.Image, quality: int) -> bytes:
    output = io.BytesIO()
    image.save(output, format="JPEG", quality=quality)
    return output.getvalue()


class StreamProcessor:
    """Decodes the upstream MJPEG on one thread and runs YOLO/SAM2 on another.

    The viewer stream stays near real time: each new camera frame is drawn with the
    most recent finished detections instead of waiting behind a slow inference step.
    """

    def __init__(
        self,
        *,
        stream_client: MJPEGStreamClient,
        detector: YoloV8Detector,
        sam2_refiner: Optional[Sam2VideoRefiner],
        jpeg_quality: int,
        inference_fps: float,
        source_fps: float,
        target_class: str,
    ) -> None:
        self.stream_client = stream_client
        self.detector = detector
        self.sam2_refiner = sam2_refiner
        self.jpeg_quality = jpeg_quality
        self.inference_interval = 0.0 if inference_fps <= 0 else 1.0 / inference_fps
        self.source_interval = 0.0 if source_fps <= 0 else 1.0 / source_fps
        self.target_class = target_class
        self._state_lock = threading.Lock()
        self._latest_rgb: Optional[Image.Image] = None
        self._latest_jpeg: Optional[bytes] = None
        self._latest_detections: List[Detection] = []
        self._stop_event = threading.Event()

        # Condition used to wake MJPEG clients the instant a new annotated
        # frame is ready, instead of having each client sleep-poll.
        self._jpeg_condition = threading.Condition(threading.Lock())

    def start(self) -> None:
        threading.Thread(target=self._run_capture_loop, name="capture-loop", daemon=True).start()
        threading.Thread(target=self._run_inference_loop, name="inference-loop", daemon=True).start()

    def mjpeg_generator(self) -> Iterable[bytes]:
        """Yields MJPEG boundary frames.  Blocks on a Condition until the
        capture thread publishes a new frame — no busy-polling sleep needed.
        """
        last_seen: Optional[bytes] = None
        while not self._stop_event.is_set():
            with self._jpeg_condition:
                # Block until the capture thread signals a new frame, or
                # until the 1-second timeout fires (safety net so we can
                # check _stop_event and not hang forever on shutdown).
                self._jpeg_condition.wait_for(
                    lambda: self._latest_jpeg is not last_seen or self._stop_event.is_set(),
                    timeout=1.0,
                )
                jpeg = self._latest_jpeg

            if jpeg is None or jpeg is last_seen:
                continue

            last_seen = jpeg
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self._jpeg_condition:
            return self._latest_jpeg

    def _run_inference_loop(self) -> None:
        last_inference_at = 0.0
        while not self._stop_event.is_set():
            now = time.time()
            if self.inference_interval > 0 and now - last_inference_at < self.inference_interval:
                time.sleep(min(0.02, self.inference_interval - (now - last_inference_at)))
                continue

            with self._state_lock:
                image = self._latest_rgb
                image_copy = image.copy() if image is not None else None
            if image_copy is None:
                time.sleep(0.02)
                continue

            last_inference_at = time.time()
            try:
                detections = self.detector.predict(image_copy)

                # Drop every detection that isn't the target class (e.g. backpacks,
                # chairs, TVs) before passing to SAM2 or the drawing step.
                detections = [d for d in detections if d.label == self.target_class]

                if self.sam2_refiner is not None:
                    detections = self.sam2_refiner.refine(image_copy, detections)
                with self._state_lock:
                    self._latest_detections = detections
            except Exception:
                logging.exception("Inference failed; keeping previous detections.")

    def _run_capture_loop(self) -> None:
        for image in self.stream_client.frames():
            if self._stop_event.is_set():
                break

            with self._state_lock:
                self._latest_rgb = image
                detections = list(self._latest_detections)

            annotated = draw_detections(image, detections, self.target_class)
            jpeg_bytes = encode_jpeg(annotated, self.jpeg_quality)

            # Publish new frame and wake all waiting MJPEG client threads.
            # _latest_jpeg is owned by _jpeg_condition; _state_lock owns
            # _latest_rgb and _latest_detections only.
            with self._jpeg_condition:
                self._latest_jpeg = jpeg_bytes
                self._jpeg_condition.notify_all()

            if self.source_interval:
                time.sleep(self.source_interval)


def create_app(processor: StreamProcessor) -> Flask:
    app = Flask(__name__)

    @app.route("/")
    def index() -> str:
        return """
        <html>
          <head>
            <title>Duckie Drone YOLOv8 + SAM2 Stream</title>
            <style>
              body { font-family: sans-serif; background: #111; color: #f5f5f5; margin: 24px; }
              img { max-width: 100%; border: 2px solid #444; border-radius: 8px; }
            </style>
          </head>
          <body>
            <h1>Duckie Drone YOLOv8 + SAM2 Stream</h1>
            <img src="/stream.mjpeg" alt="annotated stream" />
          </body>
        </html>
        """

    @app.route("/stream.mjpeg")
    def stream() -> Response:
        return Response(processor.mjpeg_generator(), mimetype="multipart/x-mixed-replace; boundary=frame")

    return app


def build_sam2_refiner(args: argparse.Namespace) -> Optional[Sam2VideoRefiner]:
    if args.disable_sam2:
        logging.info("SAM2 disabled; serving YOLOv8 boxes only.")
        return None

    logging.info("Using SAM2 video predictor with checkpoint: %s", args.sam2_checkpoint)
    return Sam2VideoRefiner(
        config_name=args.sam2_config,
        checkpoint_path=args.sam2_checkpoint,
        window_size=args.sam2_window_size,
        target_class=args.target_class,
    )


def main() -> None:
    configure_logging()
    args = parse_args()

    stream_client = MJPEGStreamClient(url=args.source_url, timeout=args.stream_timeout)
    detector = YoloV8Detector(
        model_path=args.yolo_model,
        confidence_threshold=args.confidence_threshold,
        max_detections=args.max_detections,
        imgsz=args.yolo_imgsz,
        half=args.yolo_half,
    )
    sam2_refiner = build_sam2_refiner(args)

    processor = StreamProcessor(
        stream_client=stream_client,
        detector=detector,
        sam2_refiner=sam2_refiner,
        jpeg_quality=args.jpeg_quality,
        inference_fps=args.inference_fps,
        source_fps=args.source_fps,
        target_class=args.target_class,
    )
    processor.start()

    app = create_app(processor)
    logging.info("Local viewer: http://127.0.0.1:%s", args.serve_port)
    app.run(host=args.serve_host, port=args.serve_port, threaded=True)


if __name__ == "__main__":
    main()
