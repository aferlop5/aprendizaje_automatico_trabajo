#!/usr/bin/env python3
"""Detector de vocales LSE en tiempo real con tres modos de entrada."""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tensorflow as tf

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
except ImportError:
    mp = mp_python = mp_vision = None

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "best_model.keras"
CONFIG_PATH = ROOT / "best_model_config.json"
DEFAULT_HAND_MODEL = ROOT / "models" / "hand_landmarker.task"
DEBUG_DIR = ROOT / "realtime_debug"
DEFAULT_CLASSES = ["A", "E", "I", "O", "U"]
HAND_MARGIN = 0.25


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clasificación de vocales LSE con webcam")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--mode", choices=("mediapipe", "manual_roi", "full_frame"), default="mediapipe")
    parser.add_argument("--hand-model", type=Path, default=DEFAULT_HAND_MODEL)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--smooth", type=int, default=7, help="Ventana del promedio de probabilidades")
    parser.add_argument("--min-confidence", type=float, default=0.85)
    parser.add_argument("--roi-size", type=int, default=500, help="Lado de la ROI central en píxeles")
    parser.add_argument("--debug-dir", type=Path, default=DEBUG_DIR)
    flip = parser.add_mutually_exclusive_group()
    flip.add_argument("--flip", dest="flip", action="store_true", default=True)
    flip.add_argument("--no-flip", dest="flip", action="store_false")
    return parser.parse_args()


def load_artifacts() -> tuple[tf.keras.Model, str, list[str], tuple[int, int]]:
    if not MODEL_PATH.exists(): raise FileNotFoundError(f"No se encuentra el modelo: {MODEL_PATH}")
    if not CONFIG_PATH.exists(): raise FileNotFoundError(f"No se encuentra la configuración: {CONFIG_PATH}")
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    model_name = config["architecture"]
    classes = config.get("classes", DEFAULT_CLASSES)
    image_size = tuple(config.get("image_size", [224, 224]))
    if list(classes) != DEFAULT_CLASSES: raise ValueError(f"Orden de clases inesperado: {classes}")
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    expected = (None, image_size[0], image_size[1], 3)
    if tuple(model.input_shape) != expected: raise ValueError(f"Entrada {model.input_shape}; esperada {expected}")
    if model.output_shape[-1] != len(classes): raise ValueError("Número de salidas incompatible con las clases")
    return model, model_name, classes, image_size


def preprocess(frame_bgr: np.ndarray, model_name: str, image_size: tuple[int, int]) -> np.ndarray:
    """Replica exactamente el preprocesado del notebook y evita doble normalización."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    image = cv2.resize(rgb, (image_size[1], image_size[0]), interpolation=cv2.INTER_AREA).astype("float32")[None, ...]
    if model_name == "ResNet50": output = tf.keras.applications.resnet50.preprocess_input(image)
    elif model_name == "EfficientNetB3": output = image
    elif model_name == "InceptionV3": output = tf.keras.applications.inception_v3.preprocess_input(image)
    elif model_name == "Xception": output = tf.keras.applications.xception.preprocess_input(image)
    elif model_name == "LSE-CNN3": output = image / 255.0
    else: raise ValueError(f"Arquitectura no soportada: {model_name}")
    return output.numpy() if hasattr(output, "numpy") else np.asarray(output)


def square_crop(frame: np.ndarray, points_xy: np.ndarray, margin: float = HAND_MARGIN):
    """Bounding box cuadrada de landmarks con el margen del 25 % del dataset."""
    if frame.size == 0 or points_xy.size == 0 or not np.isfinite(points_xy).all(): return None, None
    height, width = frame.shape[:2]
    x_min, y_min = points_xy.min(axis=0); x_max, y_max = points_xy.max(axis=0)
    side = max(x_max - x_min, y_max - y_min)
    if side <= 1: return None, None
    side *= 1 + 2 * margin
    cx, cy = (x_min + x_max) / 2, (y_min + y_max) / 2
    left, top = int(round(cx - side / 2)), int(round(cy - side / 2))
    right, bottom = int(round(cx + side / 2)), int(round(cy + side / 2))
    left, top, right, bottom = max(0, left), max(0, top), min(width, right), min(height, bottom)
    if right <= left or bottom <= top: return None, None
    crop = frame[top:bottom, left:right]
    return (crop.copy(), (left, top, right, bottom)) if crop.size else (None, None)


def central_roi(frame: np.ndarray, roi_size: int):
    height, width = frame.shape[:2]; side = max(2, min(roi_size, width, height))
    left, top = (width - side) // 2, (height - side) // 2
    return frame[top:top + side, left:left + side].copy(), (left, top, left + side, top + side)


class HandTracker:
    def __init__(self, model_path: Path):
        if mp is None: raise RuntimeError("Falta mediapipe. Instala las dependencias del README.")
        if not model_path.exists(): raise FileNotFoundError(f"Falta el asset de MediaPipe: {model_path}")
        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp_vision.RunningMode.VIDEO, num_hands=1,
            min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5)
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self._landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms)
        if not result.hand_landmarks: return None
        landmarks = result.hand_landmarks[0]; height, width = frame_bgr.shape[:2]
        points = np.array([(p.x * width, p.y * height) for p in landmarks], dtype=np.float32)
        crop, bbox = square_crop(frame_bgr, points)
        return None if crop is None else {"crop": crop, "bbox": bbox, "points": points, "landmarks": landmarks}

    def close(self): self._landmarker.close()


def draw_landmarks(frame, detection):
    if not detection: return
    left, top, right, bottom = detection["bbox"]
    cv2.rectangle(frame, (left, top), (right, bottom), (0, 220, 0), 2)
    for x, y in detection["points"]: cv2.circle(frame, (int(x), int(y)), 3, (255, 180, 0), -1)


def draw_probabilities(probabilities, classes, size=(360, 250)):
    width, height = size; panel = np.full((height, width, 3), 28, dtype=np.uint8)
    for index, (label, probability) in enumerate(zip(classes, probabilities)):
        y = 35 + index * 42; value = float(probability)
        cv2.putText(panel, label, (15, y), cv2.FONT_HERSHEY_SIMPLEX, .7, (235, 235, 235), 2, cv2.LINE_AA)
        cv2.rectangle(panel, (55, y - 18), (55 + int(max(0, min(1, value)) * 240), y), (80, 180, 255), -1)
        cv2.putText(panel, f"{value:.1%}", (305, y), cv2.FONT_HERSHEY_SIMPLEX, .55, (235, 235, 235), 1, cv2.LINE_AA)
    return panel


def draw_overlay(frame, label, confidence, fps, hand_ms, cnn_ms, mode):
    color = (40, 210, 40) if label not in {"Sin mano detectada", "Gesto incierto"} else (0, 190, 255)
    cv2.rectangle(frame, (15, 15), (560, 145), (20, 20, 20), -1)
    cv2.putText(frame, f"{label}  {confidence:.1%}", (30, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3, cv2.LINE_AA)
    cv2.putText(frame, f"FPS {fps:.1f} | mano {hand_ms:.1f} ms | CNN {cnn_ms:.1f} ms", (30, 92), cv2.FONT_HERSHEY_SIMPLEX, .55, (235, 235, 235), 2, cv2.LINE_AA)
    cv2.putText(frame, f"modo: {mode} | S guardar | Q/ESC salir", (30, 122), cv2.FONT_HERSHEY_SIMPLEX, .5, (210, 210, 210), 1, cv2.LINE_AA)


def save_debug(args, original, crop, detection, label, probabilities, classes, model_name):
    args.debug_dir.mkdir(parents=True, exist_ok=True); stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    stem = args.debug_dir / f"case_{stamp}"
    cv2.imwrite(str(stem.with_name(stem.name + "_original.jpg")), original)
    if crop is not None: cv2.imwrite(str(stem.with_name(stem.name + "_crop_224.jpg")), cv2.resize(crop, (224, 224)))
    metadata = {"timestamp": datetime.now().astimezone().isoformat(), "model": model_name, "mode": args.mode,
                "prediction": label, "classes": classes,
                "probabilities": {n: float(v) for n, v in zip(classes, probabilities)},
                "bbox_xyxy": list(detection["bbox"]) if detection else None,
                "landmarks_xy": detection["points"].tolist() if detection else None}
    stem.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return stem


def main() -> int:
    args = parse_args()
    if args.smooth < 1 or not 0 <= args.min_confidence <= 1: raise ValueError("Parámetros de suavizado/confianza inválidos")
    model, model_name, classes, image_size = load_artifacts()
    tracker = HandTracker(args.hand_model) if args.mode == "mediapipe" else None
    camera = cv2.VideoCapture(args.camera); camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width); camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not camera.isOpened(): raise RuntimeError(f"No se pudo abrir la webcam {args.camera}. Prueba --camera 1.")
    history: deque[np.ndarray] = deque(maxlen=args.smooth); last_tick = cv2.getTickCount(); timestamp_ms = 0
    print(f"Modelo: {model_name} | modo: {args.mode} | clases: {', '.join(classes)}")
    try:
        while True:
            ok, original = camera.read()
            if not ok: break
            inference_frame = cv2.flip(original, 1) if args.flip else original.copy(); display_frame = inference_frame.copy()
            timestamp_ms = max(timestamp_ms + 1, int(time.monotonic() * 1000))
            hand_start = time.perf_counter(); detection = None
            if tracker is not None:
                detection = tracker.detect(inference_frame, timestamp_ms); crop = detection["crop"] if detection else None
            elif args.mode == "manual_roi":
                crop, bbox = central_roi(inference_frame, args.roi_size); detection = {"crop": crop, "bbox": bbox, "points": np.empty((0, 2))}
            else:
                crop, bbox = inference_frame.copy(), (0, 0, inference_frame.shape[1], inference_frame.shape[0]); detection = {"crop": crop, "bbox": bbox, "points": np.empty((0, 2))}
            hand_ms = (time.perf_counter() - hand_start) * 1000; cnn_ms = 0.0; probabilities = np.zeros(len(classes), dtype=np.float32)
            if crop is None or crop.size == 0:
                history.clear(); label, confidence = "Sin mano detectada", 0.0
            else:
                cnn_start = time.perf_counter(); probabilities = model.predict(preprocess(crop, model_name, image_size), verbose=0)[0].astype(np.float32); cnn_ms = (time.perf_counter() - cnn_start) * 1000
                history.append(probabilities); probabilities = np.mean(np.stack(history), axis=0); index = int(np.argmax(probabilities)); confidence = float(probabilities[index]); label = classes[index] if confidence >= args.min_confidence else "Gesto incierto"
            draw_landmarks(display_frame, detection); now = cv2.getTickCount(); fps = cv2.getTickFrequency() / max(now - last_tick, 1); last_tick = now
            draw_overlay(display_frame, label, confidence, fps, hand_ms, cnn_ms, args.mode); cv2.imshow("Detector de vocales LSE", display_frame)
            if crop is not None and crop.size: cv2.imshow("Recorte CNN 224x224", cv2.resize(crop, (224, 224)))
            cv2.imshow("Probabilidades", draw_probabilities(probabilities, classes)); key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27): break
            if key in (ord("s"), ord("S")):
                print(f"Caso guardado en {save_debug(args, original, crop, detection, label, probabilities, classes, model_name)}.*")
    finally:
        camera.release(); cv2.destroyAllWindows()
        if tracker is not None: tracker.close()
    return 0


if __name__ == "__main__": raise SystemExit(main())
