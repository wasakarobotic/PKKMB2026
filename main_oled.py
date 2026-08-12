"""
Main loop: capture -> detect -> track -> control -> kirim ke motor hexapod.

GANTI:
HexapodInterface di bawah sekarang sudah mencoba menghubungkan ke modul
`locomotion.py` untuk gait tripod. Jika dependensi servo tidak tersedia,
kode tetap berjalan sebagai stub.
"""

import time
import cv2

try:
    from oled_display import oledDisplay    
except Exception as e:
    oled_display = None
    print(f"[WARN] Gagal import oled_display: {e}")
    import locomotion
except Exception:
    locomotion = None
from detector import PersonDetector
from tracker import TargetTracker
from controller import FollowController


class HexapodInterface:
    """Adapter untuk menghubungkan kontrol mengikuti orang ke driver hexapod."""

    def __init__(self, devicename="/dev/ttyUSB0", baudrate=1000000):
        self._robot = None
        self._phase = 0.0
        self._last_t = None
        self._idle_timer = 0.0
        self._idle_mode = "BREATHE"   # Mode idle acak: "BREATHE" (Napas) atau "WAVE" (Dadah)
        self._idle_duration = 3.5     # Durasi mode idle acak (3-5 detik)
        self._enabled = False
        self.devicename = devicename
        self.baudrate = baudrate
        self._greeting_timer = 0.0

    def connect(self):
        if locomotion is None:
            print("[WARN] modul locomotion tidak tersedia. Menjalankan dalam mode simulasi/stub.")
            return

        self._robot = locomotion.Hexapod(devicename=self.devicename, baudrate=self.baudrate)
        self._robot.connect()
        self._robot.enable_torque()
        self._robot.stand_by()
        self._last_t = time.time()
        self._enabled = True
        print(f"[INFO] Hexapod connected on {self.devicename} @ {self.baudrate} bps.")

    def set_motion(self, turn_rate, forward_speed):
        if not self._enabled or self._robot is None:
            return

        now = time.time()
        dt = now - self._last_t if self._last_t is not None else 0.02
        self._last_t = now
        self._phase += dt

        # Balikkan tanda forward_speed (-forward_speed) karena gerak gait tripod
        # vx positif pada locomotion bergerak ke belakang, sehingga -forward_speed bergerak MAJU.
        vx = max(-1.0, min(1.0, -forward_speed))
        wz = max(-1.0, min(1.0, turn_rate))

        import math
        if abs(vx) < 0.01 and abs(wz) < 0.01:
            # Animasi napas (breathing) saat diam di posisi HOLD_DISTANCE
            z_breathing = 5.0 + 0.4 * math.sin(2 * math.pi * self._phase / 3.0)
            self._robot.stand_by(x=7.0, y=0.0, z=z_breathing)
        else:
            self._robot.step(self._phase, vx, 0.0, wz)

    def play_greeting(self, dt):
        if not self._enabled or self._robot is None:
            return

        self._phase += dt
        self._greeting_timer -= dt
        
        import math
        # Bow cycle durasi total 1.2 detik
        if self._greeting_timer > 0.6:
            progress = (1.2 - self._greeting_timer) / 0.6  # 0 ke 1
        else:
            progress = self._greeting_timer / 0.6  # 1 ke 0

        z = 5.0 - 1.2 * progress
        x = 7.0 + 0.8 * progress
        self._robot.stand_by(x=x, y=0.0, z=z)

    def start_greeting(self):
        self._greeting_timer = 1.2

    def is_greeting(self):
        return self._greeting_timer > 0.0

    def idle_animation(self, dt):
        """Animasi acak (Randomized Idle): Animasi Napas (Breathing) & Dadah Kaki Depan (Waving)."""
        if not self._enabled or self._robot is None:
            return

        import math
        import random

        self._phase += dt
        self._idle_timer += dt

        # Switch mode idle secara acak setiap 3.0 - 5.0 detik
        if self._idle_timer >= self._idle_duration:
            self._idle_timer = 0.0
            self._idle_duration = random.uniform(3.0, 5.0)
            self._idle_mode = random.choice(["BREATHE", "WAVE"])

        if self._idle_mode == "BREATHE":
            # 1. Animasi Napas: Berdiri diam dengan gerak z sinusoidal halus
            z_breathing = 5.0 + 0.4 * math.sin(2 * math.pi * self._phase / 2.5)
            self._robot.stand_by(x=7.0, y=0.0, z=z_breathing)

        elif self._idle_mode == "WAVE":
            # 2. Animasi Dadah: 5 kaki menopang, kaki depan kanan (L4) diangkat & dikibas
            z_breathing = 5.0 + 0.3 * math.sin(2 * math.pi * self._phase / 2.5)
            c_std, f_std, t_std = locomotion.calculate_ik(7.0, 0.0, z_breathing)

            # Coxa (servo 10 - pangkal): melambai kiri-kanan
            c_wave = c_std + int(75 * math.sin(7.0 * self._phase))
            # Femur (servo 11 - tengah): terangkat jauh lebih tinggi ke atas
            f_wave = max(100, f_std - 180)
            # Tibia (servo 12 - PALING LUAR): TERANGKAT KE ATAS (+ 230) + kibasan melambai
            t_wave = min(950, t_std + 230 + int(50 * math.sin(7.0 * self._phase)))

            for leg_name, leg_ids in locomotion.LEGS.items():
                if leg_name == "L4_DepanKanan":
                    self._robot.move_servo(leg_ids[0], c_wave)  # Pangkal (Coxa)
                    self._robot.move_servo(leg_ids[1], f_wave)  # Tengah (Femur)
                    self._robot.move_servo(leg_ids[2], t_wave)  # Paling Luar (Tibia) -> Terangkat & Melambai
                else:
                    self._robot.move_servo(leg_ids[0], c_std)
                    self._robot.move_servo(leg_ids[1], f_std)
                    self._robot.move_servo(leg_ids[2], t_std)

    def stop(self):
        # Memanggil step dengan kecepatan 0 agar robot diam tanpa memicu fungsi napas
        if self._enabled and self._robot is not None:
            self._robot.step(self._phase, 0.0, 0.0, 0.0)

    def shutdown(self):
        if self._robot is None:
            return
        try:
            self._robot.shutdown()
        except Exception as exc:
            print(f"[WARN] gagal shutdown hexapod: {exc}")


def open_camera(width=640, height=480, fps=30):
    # CSI camera Jetson Nano (IMX219 dsb), pakai GStreamer pipeline:
    # gst_str = (
    #     f"nvarguscamerasrc ! video/x-raw(memory:NVMM), width={width}, height={height}, "
    #     f"framerate={fps}/1 ! nvvidconv ! video/x-raw, format=BGRx ! videoconvert ! "
    #     f"video/x-raw, format=BGR ! appsink"
    # )
    # return cv2.VideoCapture(gst_str, cv2.CAP_GSTREAMER)

    # USB webcam:
    return cv2.VideoCapture(0)


def main():
    # 2. Di dalam main(): gunakan nama variabel `oled`
    oled = None
    if oled_display is not None:
        try:
            oled = oled_display.OledDisplay(enabled=True)
            oled.show_boot(title="WASAKA", subtitle="HEXAPOD")
            time.sleep(2)
        except Exception as e:
            print(f"[OLED] Gagal inisialisasi: {e}")

    detector = PersonDetector(weights_path="yolov8n.onnx", conf_thres=0.4, img_size=320)
    tracker = TargetTracker(switch_area_ratio=1.3, max_center_jump=120, lost_grace_frames=8)
    controller = FollowController(
        frame_w=w, frame_h=h,
        use_width=True,                 # Menggunakan LEBAR (w) target, mengabaikan tinggi (h)
        w_target_px=int(w * 0.38),      # Lebar target ideal diperbesar (~38% frame, misal ~243px pada 640px) -> robot maju lebih dekat
        w_too_close_px=int(w * 0.52),   # Lebar target terlalu dekat diperbesar (~52% frame, misal ~332px pada 640px)
        w_deadband_px=int(w * 0.03),    # Toleransi rentang diam (~3% dari lebar frame, misal ~19px)
        backward_speed=-0.25,           # Kecepatan mundur saat terlalu dekat
    )
    robot = HexapodInterface()
    robot.connect()

    prev_t = time.time()
    fps_log_t = prev_t
    frame_count = 0
    fps = 0.0
    prev_track_state = "SEARCH"

    import os
    # Cek apakah layar tersedia (untuk local test), jika tidak (headless robot) abaikan imshow
    show_window = "DISPLAY" in os.environ

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            now = time.time()
            dt = now - prev_t
            prev_t = now

            # Hitung FPS secara smooth
            current_fps = 1.0 / max(1e-6, dt)
            fps = 0.9 * fps + 0.1 * current_fps

            detections = detector.detect(frame)
            target, track_state = tracker.update(detections)
            turn_rate, forward_speed, ctrl_state = controller.compute(target, dt)

            # Deteksi transisi target baru (SEARCH -> TRACKING)
            if track_state == "TRACKING" and prev_track_state == "SEARCH":
                robot.start_greeting()
            prev_track_state = track_state

            if track_state == "SEARCH":
                robot.idle_animation(dt)
            elif robot.is_greeting():
                robot.play_greeting(dt)
            else:
                # forward_speed:
                # > 0 (APPROACH): Lebar kecil / target jauh -> MAJU
                # == 0 (HOLD_DISTANCE): Lebar pas -> DIAM / STOP
                # < 0 (TOO_CLOSE): Lebar besar / terlalu dekat -> MUNDUR
                robot.set_motion(turn_rate, forward_speed)

            # Jika display/layar terdeteksi, tampilkan feedback visual
            if show_window:
                # Gambar semua deteksi
                for det in detections:
                    x1, y1, x2, y2 = map(int, det["bbox"])
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f"person {det['conf']:.2f}", (x1, y1 - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

                # Gambar target aktif yang sedang di-track (merah)
                if target is not None:
                    x1, y1, x2, y2 = map(int, target["bbox"])
                    w_box = int(target.get("w", x2 - x1))
                    h_box = int(target["h"])
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                    cv2.putText(frame, f"TARGET (w={w_box}px, h={h_box}px)", (x1, y1 - 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                # Tampilkan FPS dan State di layar
                cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                cv2.putText(frame, f"State: {track_state} | {ctrl_state}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

                cv2.imshow("Hexapod Person Follower", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_count += 1
            if now - fps_log_t >= 2.0:
                print(f"[FPS] {frame_count / (now - fps_log_t):.1f} (smooth: {fps:.1f}) | track={track_state} ctrl={ctrl_state}")
                frame_count = 0
                fps_log_t = now

    except KeyboardInterrupt:
        pass
    finally:
        robot.stop()
        robot.shutdown()
        if oled is not None:
            oled.clear()
        cap.release()
        if show_window:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
