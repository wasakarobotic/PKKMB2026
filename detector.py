"""
YOLOv8 person detector wrapper untuk Jetson Nano / PC.

Mendukung model YOLOv8 ONNX (baik versi official COCO maupun custom 1-class).
Inference menggunakan ONNX Runtime, sedangkan Non-Maximum Suppression (NMS)
menggunakan OpenCV DNN untuk efisiensi tinggi tanpa dependensi PyTorch di runtime.
"""

import os
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


class PersonDetector:
    def __init__(self, weights_path="yolov8n.onnx", conf_thres=0.4, nms_thres=0.45, img_size=320, device="auto"):
        self.device = device.lower()
        self.conf_thres = conf_thres
        self.nms_thres = nms_thres
        self.img_size = img_size
        self.weights_path = weights_path
        self.target_class_id = 0  # 0 = 'person' pada dataset COCO
        self.session = None
        self.input_name = None
        self._load_model()

    def _resolve_model_path(self):
        project_dir = Path(__file__).resolve().parent
        candidates = []

        raw_path = self.weights_path.strip()
        if raw_path:
            candidates.append(Path(raw_path))
            candidates.append(project_dir / raw_path)
            candidates.append(project_dir / "model" / raw_path)

        if raw_path.endswith(".pt"):
            base = raw_path[:-3]
            candidates.append(Path(f"{base}.onnx"))
            candidates.append(project_dir / f"{base}.onnx")
            candidates.append(project_dir / "model" / f"{base}.onnx")

        # Tambahan khusus untuk path seperti /model/model.onnx
        if raw_path.startswith("/"):
            candidates.append(Path(raw_path.lstrip("/")))
            candidates.append(project_dir / raw_path.lstrip("/"))

        seen = set()
        for candidate in candidates:
            try:
                resolved = candidate.resolve(strict=False)
            except Exception:
                continue
            if resolved in seen:
                continue
            seen.add(resolved)
            if resolved.exists() and resolved.is_file():
                return str(resolved)

        raise FileNotFoundError(
            f"Model tidak ditemukan: {self.weights_path}. Siapkan file .onnx atau export dari .pt."
        )

    def _get_providers(self):
        available_providers = set(ort.get_available_providers())

        if self.device == "cpu":
            return ["CPUExecutionProvider"]

        providers = []
        if "TensorrtExecutionProvider" in available_providers:
            providers.append("TensorrtExecutionProvider")
        elif "CUDAExecutionProvider" in available_providers:
            providers.append("CUDAExecutionProvider")

        if not providers:
            print("[INFO] GPU provider tidak tersedia, memakai CPU.")
            return ["CPUExecutionProvider"]

        if self.device == "gpu":
            return providers + ["CPUExecutionProvider"]

        return providers + ["CPUExecutionProvider"]

    def _load_model(self):
        model_path = self._resolve_model_path()
        print(f"[INFO] Memuat model: {model_path}")

        providers = self._get_providers()
        print(f"[INFO] ONNX Runtime providers: {providers}")

        self.session = ort.InferenceSession(model_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name

    def detect(self, frame_bgr):
        """
        frame_bgr: HxWx3 numpy array (BGR, dari cv2.VideoCapture)
        returns: list of dict {bbox, conf, area, h, cx, cy}
        """
        h, w = frame_bgr.shape[:2]
        
        # Preprocessing: resize ke ukuran model, konversi BGR ke RGB, normalisasi 1/255.0
        blob = cv2.dnn.blobFromImage(
            frame_bgr,
            scalefactor=1.0 / 255.0,
            size=(self.img_size, self.img_size),
            swapRB=True,
            crop=False,
        )
        
        # Jalankan inference ONNX Runtime
        outputs = self.session.run(None, {self.input_name: blob})
        output = outputs[0]
        
        return self._postprocess(output, frame_w=w, frame_h=h)

    def _postprocess(self, output, frame_w, frame_h):
        # Hapus dimensi batch jika ada
        if output.ndim == 3:
            pred = output[0]
        elif output.ndim == 2:
            pred = output
        else:
            return []

        # Format output YOLOv8: [4 + num_classes, num_anchors]
        # Transpose agar menjadi [num_anchors, 4 + num_classes] untuk mempermudah iterasi
        pred = np.transpose(pred)
        num_anchors, num_cols = pred.shape
        num_classes = num_cols - 4

        boxes = []
        confidences = []
        
        # Faktor skala untuk mengembalikan koordinat ke ukuran frame asli
        scale_x = frame_w / self.img_size
        scale_y = frame_h / self.img_size

        for i in range(num_anchors):
            row = pred[i]
            # YOLOv8 bounding box format: [x_center, y_center, width, height]
            x_center, y_center, w_box, h_box = row[:4]
            
            # Ambil skor class target (person)
            if num_classes == 1:
                conf = row[4]
            else:
                conf = row[4 + self.target_class_id]

            if conf < self.conf_thres:
                continue

            # Konversi center-based [cx, cy, w, h] ke top-left [x_min, y_min, w, h]
            x1 = x_center - w_box / 2.0
            y1 = y_center - h_box / 2.0

            # Kembalikan koordinat ke resolusi asli kamera
            x1_scaled = max(0.0, x1 * scale_x)
            y1_scaled = max(0.0, y1 * scale_y)
            w_scaled = min(frame_w - x1_scaled, w_box * scale_x)
            h_scaled = min(frame_h - y1_scaled, h_box * scale_y)

            if w_scaled <= 0 or h_scaled <= 0:
                continue

            boxes.append([float(x1_scaled), float(y1_scaled), float(w_scaled), float(h_scaled)])
            confidences.append(float(conf))

        # Terapkan Non-Maximum Suppression (NMS) menggunakan OpenCV
        dets = []
        if len(boxes) > 0:
            indices = cv2.dnn.NMSBoxes(boxes, confidences, self.conf_thres, self.nms_thres)
            if len(indices) > 0:
                # Normalisasi format return indices dari NMSBoxes untuk berbagai versi OpenCV
                if isinstance(indices, np.ndarray):
                    indices = indices.flatten()
                for idx in indices:
                    x1, y1, w_box, h_box = boxes[idx]
                    conf = confidences[idx]
                    x2 = x1 + w_box
                    y2 = y1 + h_box
                    
                    dets.append({
                        "bbox": (float(x1), float(y1), float(x2), float(y2)),
                        "conf": float(conf),
                        "area": float(w_box * h_box),
                        "h": float(h_box),
                        "w": float(w_box),
                        "cx": float(x1 + w_box / 2.0),
                        "cy": float(y1 + h_box / 2.0),
                    })

        return dets
