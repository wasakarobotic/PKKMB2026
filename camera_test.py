import argparse
import time

import cv2

from detector import PersonDetector


def draw_detections(frame, detections):
    for det in detections:
        x1, y1, x2, y2 = map(int, det["bbox"])
        conf = det["conf"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"person {conf:.2f}", (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)


def open_camera(source=0, width=640, height=480):
    cap = cv2.VideoCapture(source)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def main():
    parser = argparse.ArgumentParser(description="Test kamera dan deteksi manusia YOLO.")
    parser.add_argument("--source", type=int, default=0, help="Index kamera atau path video")
    parser.add_argument("--weights", type=str, default="model/yolov8n.onnx", help="Path ke file model YOLO .onnx (contoh: model/model.onnx)")
    parser.add_argument("--conf", type=float, default=0.4, help="Confidence threshold")
    parser.add_argument("--img-size", type=int, default=320, help="Ukuran input YOLO")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "gpu"],
                        help="Pilih provider inferensi: auto/cpu/gpu")
    args = parser.parse_args()

    cap = open_camera(args.source)
    ret, frame = cap.read()
    if not ret:
        raise RuntimeError("Kamera tidak terbaca, cek koneksi/pipeline.")

    detector = PersonDetector(weights_path=args.weights, conf_thres=args.conf, img_size=args.img_size, device=args.device)

    prev_t = time.time()
    fps = 0.0
    fps_log_t = prev_t
    frame_count = 0

    print("[INFO] Tekan 'q' untuk keluar.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        detections = detector.detect(frame)
        draw_detections(frame, detections)

        now = time.time()
        dt = now - prev_t
        prev_t = now
        fps = 0.9 * fps + 0.1 * (1.0 / max(1e-6, dt))

        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(frame, f"Detections: {len(detections)}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        cv2.imshow("Camera Detection Test", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        frame_count += 1
        if now - fps_log_t >= 2.0:
            print(f"[FPS] {frame_count / (now - fps_log_t):.1f} (smooth: {fps:.1f}) | Detections: {len(detections)}")
            frame_count = 0
            fps_log_t = now

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
