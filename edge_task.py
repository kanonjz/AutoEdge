def _stage_1():
    import time

    import cv2
    import torch
    from ultralytics import YOLO


    def yolo_det(video_frame):
        plan_step = {
            "step": 1,
            "tool": "yolo11s",
            "device": "cuda",
            "inputs": {
                "cam_name": "c102_640p",
                "frame": "video_frame",
                "imgsz": 640,
            },
            "outputs": "detections",
        }

        imgsz = int(plan_step["inputs"]["imgsz"])
        print(f"YOLO inference imgsz: {imgsz}")

        model = YOLO("models/yolo11s.pt")
        device = plan_step["device"] if torch.cuda.is_available() else "cpu"
        model.to(device)

        infer_time = 0.0
        detections = []

        frame = video_frame
        _ = model(frame, imgsz=imgsz)  # Warm-up inference; excluded from latency.
        start = time.perf_counter()
        results = model(frame, imgsz=imgsz)
        infer_time += time.perf_counter() - start

        frame_det = []
        for result in results:
            for box in result.boxes:
                xyxy = box.xyxy[0].tolist()
                bbox = [int(coord) for coord in xyxy]
                confidence = float(box.conf[0].item())
                class_id = int(box.cls[0].item())
                class_name = model.names[class_id]

                frame_det.append({
                    "bbox": bbox,
                    "confidence": confidence,
                    "class_id": class_id,
                    "class_name": class_name,
                })

        detections.append(frame_det)
        print(f"YOLO latency: {infer_time * 1000:.2f} ms/frame")

        return detections
    YOLO, _replace_model = _switchable_yolo(YOLO, 'cuda')
    return yolo_det, _replace_model

def _stage_2():
    import time

    import cv2
    import numpy as np
    import torch
    from yolox.tracker.byte_tracker import BYTETracker
    from yolox.tracking_utils.timer import Timer


    def bytetrack(cam_name, detections, frame):
        if not hasattr(np, "float"):
            np.float = float

        class TrackerArgs:
            track_thresh = 0.5
            track_buffer = 30
            match_thresh = 0.8
            frame_rate = 30
            mot20 = False

        tracker = BYTETracker(TrackerArgs)
        timer = Timer()

        current_detections = detections[0] if detections else []
        det_array = np.asarray(
            [
                [
                    *detection["bbox"],
                    float(detection["confidence"]),
                ]
                for detection in current_detections
            ],
            dtype=np.float32,
        ).reshape(-1, 5)

        # Keep the requested capture/cleanup calls safe for this single-frame function.
        capture = cv2.VideoCapture()
        try:
            infer_time = 0.0

            # BYTETracker's update requires detections and image dimensions. Run one
            # warm-up update, then time the update used to produce this frame's tracks.
            detection_tensor = torch.tensor(det_array, dtype=torch.float32)
            image_size = [frame.shape[0], frame.shape[1]]

            _ = tracker.update(detection_tensor, image_size, image_size)
            start = time.perf_counter()
            tracks = tracker.update(detection_tensor, image_size, image_size)
            infer_time += time.perf_counter() - start

            print(f"Bytetrack latency: {infer_time * 1000:.2f} ms/frame")

            def iou(box_a, box_b):
                ax1, ay1, ax2, ay2 = box_a
                bx1, by1, bx2, by2 = box_b
                ix1, iy1 = max(ax1, bx1), max(ay1, by1)
                ix2, iy2 = min(ax2, bx2), min(ay2, by2)
                intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
                area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
                union = area_a + area_b - intersection
                return intersection / union if union > 0 else 0.0

            all_results = []
            for track in tracks:
                x1, y1, width, height = map(float, track.tlwh)
                bbox = [x1, y1, x1 + width, y1 + height]

                best_detection = None
                best_overlap = 0.0
                for detection in current_detections:
                    overlap = iou(bbox, detection["bbox"])
                    if overlap > best_overlap:
                        best_overlap = overlap
                        best_detection = detection

                class_id = int(best_detection["class_id"]) if best_detection else -1
                class_name = best_detection.get("class_name", "") if best_detection else ""

                all_results.append(
                    {
                        "track_id": int(track.track_id),
                        "class_id": class_id,
                        "class_name": class_name,
                        "bbox": bbox,
                    }
                )

            return all_results
        finally:
            capture.release()
            cv2.destroyAllWindows()
    return bytetrack, None

_STAGE_FACTORIES = [_stage_1, _stage_2]
_STAGE_CONFIGS = [{'function': 'yolo_det', 'values': {'cam_name': 'c102_640p', 'imgsz': 640, 'tool': 'yolo11s', 'device': 'cuda'}, 'variants': ['yolo11n', 'yolo11s', 'yolo11m', 'yolo11l', 'yolo11x'], 'detections': None, 'outputs': 'detections', 'positional': [], 'keywords': {'video_frame': 'frame'}}, {'function': 'bytetrack', 'values': {'cam_name': 'c102_640p', 'imgsz': 640, 'tool': 'bytetrack', 'device': 'cuda'}, 'variants': [], 'detections': 'detections', 'outputs': 'tracked_objects', 'positional': [], 'keywords': {'cam_name': 'cam_name', 'detections': 'detections', 'frame': 'frame'}}]
_CAMERA = 'c102_640p'
_LATENCY_TARGET = 100.0
_WINDOW_SIZE = 60
_MAX_FRAMES = None

def _switchable_yolo(constructor, device):
    """Cache the generated stage's YOLO model and replace it between frames."""
    instance = None
    options = None

    def get_model(model, *args, **kwargs):
        nonlocal instance, options
        if instance is None:
            instance = constructor(model, *args, **kwargs)
            options = args, kwargs
        return instance

    def replace_model(checkpoint):
        nonlocal instance
        args, kwargs = options
        candidate = constructor(f"models/{checkpoint}.pt", *args, **kwargs)
        candidate.to(device)
        instance = candidate

    return get_model, replace_model


def _run_streaming_pipeline():
    from collections import deque
    from contextlib import redirect_stdout
    from io import StringIO
    from math import isfinite
    from numbers import Real
    from pathlib import Path
    import json
    import re

    import cv2
    import numpy as np

    def json_value(value):
        tolist = getattr(value, "tolist", None)
        if callable(tolist):
            return tolist()
        raise TypeError(f"Cannot encode {type(value).__name__} as a frame result.")

    stages = []
    for config, factory in zip(_STAGE_CONFIGS, _STAGE_FACTORIES):
        process, switch = factory()
        variants = [
            name for name in config["variants"] if (Path("models") / f"{name}.pt").is_file()
        ]
        stages.append((config, process, switch, variants))
    active_models = [config["values"]["tool"] for config in _STAGE_CONFIGS]

    def switch_checkpoint(p95):
        if p95 > 1.1 * _LATENCY_TARGET:
            direction = -1
            priority = sorted(
                range(len(stages)), key=lambda i: -sum(sample[i] for sample in latencies)
            )
        elif p95 < 0.7 * _LATENCY_TARGET:
            direction = 1
            priority = range(len(stages))
        else:
            return None

        for index in priority:
            config, _, switch, variants = stages[index]
            current = active_models[index]
            if switch is None or current not in variants:
                continue
            while 0 <= (position := variants.index(current) + direction) < len(variants):
                checkpoint = variants[position]
                try:
                    switch(checkpoint)
                except (OSError, RuntimeError, ValueError) as error:
                    print(f"Could not load {checkpoint}: {error}", flush=True)
                    variants.pop(position)
                    continue
                active_models[index] = checkpoint
                latencies.clear()
                return {"stage": index + 1, "output": config["outputs"], "from": current, "to": checkpoint}
        return None

    capture = cv2.VideoCapture(f"videos/{_CAMERA}.mp4")
    latencies = deque(maxlen=_WINDOW_SIZE)
    frame_id = 0
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Could not open videos/{_CAMERA}.mp4")
        while _MAX_FRAMES is None or frame_id < _MAX_FRAMES:
            ok, frame = capture.read()
            if not ok:
                if _MAX_FRAMES is not None:
                    if frame_id == 0:
                        raise RuntimeError(f"Could not read a frame from videos/{_CAMERA}.mp4")
                    break
                capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError(f"Could not rewind videos/{_CAMERA}.mp4")

            frame_outputs = {}
            stage_times = []
            frame_id += 1
            for config, process, _, _ in stages:
                stage_inputs = dict(config["values"], frame=frame, frame_id=frame_id)
                if config["detections"] is not None:
                    stage_inputs["detections"] = frame_outputs[config["detections"]]
                args = [stage_inputs[key] for key in config["positional"]]
                kwargs = {name: stage_inputs[key] for name, key in config["keywords"].items()}

                with redirect_stdout(StringIO()) as capture_output:
                    result = process(*args, **kwargs)
                output = capture_output.getvalue()
                print(output, end="", flush=True)

                if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], Real):
                    result, elapsed = result
                else:
                    # These summaries report model-call time per frame in the original prompts.
                    # The OCR "Inference-only" summary can be per crop and is excluded.
                    matches = re.findall(
                        r"(?im)^\s*[\w-]+\s+latency\s*[:=]\s*(\d+(?:\.\d+)?)\s*ms/frame\b",
                        output,
                    )
                    elapsed = float(matches[-1]) if matches else None
                if elapsed is not None and (not isfinite(elapsed) or elapsed < 0):
                    raise ValueError(f"{config['function']} returned invalid latency in ms.")
                frame_outputs[config["outputs"]] = result
                stage_times.append(elapsed)

            total_ms = None
            p95 = None
            if any(elapsed is None for elapsed in stage_times):
                print(f"FRAME {frame_id} LAT_MS unavailable", flush=True)
            else:
                total_ms = sum(stage_times)
                latencies.append(stage_times)
                print(f"FRAME {frame_id} LAT_MS {total_ms:.2f}", flush=True)
                if len(latencies) == _WINDOW_SIZE:
                    p95 = float(np.percentile([sum(sample) for sample in latencies], 95))
                    print(f"MONITOR P95 {p95:.2f} ms/frame | target {_LATENCY_TARGET:g}", flush=True)

            models_used = {config["outputs"]: name for config, name in zip(_STAGE_CONFIGS, active_models)}
            switch = switch_checkpoint(p95) if p95 is not None and _MAX_FRAMES is None else None
            record = {
                "frame_id": frame_id,
                "latency_ms": {config["outputs"]: elapsed for config, elapsed in zip(_STAGE_CONFIGS, stage_times)},
                "models": models_used,
                "switch": switch,
                "total_ms": total_ms,
                "p95_ms": p95,
                "results": frame_outputs,
            }
            print("AUTOEDGE_FRAME " + json.dumps(record, default=json_value, allow_nan=False), flush=True)
        if _MAX_FRAMES is not None:
            print(f"Validated {frame_id} frame(s).", flush=True)
    except KeyboardInterrupt:
        print("Stopped monitoring.", flush=True)
    finally:
        capture.release()


if __name__ == "__main__":
    _run_streaming_pipeline()
