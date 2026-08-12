# Hexapod Person-Following (Bazar Demo)

## Arsitektur

```
Camera -> PersonDetector (YOLO, class=person)
       -> TargetTracker (1 target, hysteresis anti-flicker)
       -> FollowController (bbox -> turn_rate, forward_speed)
       -> HexapodInterface (adapter, HARUS diisi manual)
```

## State machine

- **SEARCH**: tidak ada target valid (lost_count > lost_grace_frames).
  Robot stop translasi, jalankan idle_animation() (kepala/antena/LED),
  jangan diam kaku atau nyasar di depan penonton.
- **TRACKING / APPROACH / HOLD_DISTANCE / TOO_CLOSE**: target valid,
  kontrol aktif. TOO_CLOSE = berhenti maju tapi tetap boleh reorientasi.
- **LOST_GRACE**: target hilang sesaat (oklusi, keluar frame sebentar).
  Command terakhir dipertahankan beberapa frame sebelum jatuh ke SEARCH.
  Ini yang mencegah robot berhenti kaget tiap ada orang lain lewat sebentar.

## Parameter yang WAJIB dikalibrasi di lokasi asli (bukan tebakan)

| Parameter | Lokasi | Cara kalibrasi |
|---|---|---|
| `h_target_px` | controller.py | Taruh orang di jarak following ideal, ukur tinggi bbox rata-rata |
| `h_too_close_px` | controller.py | Taruh orang di jarak "terlalu dekat", ukur tinggi bbox |
| `conf_thres` | detector.py | Naikkan kalau banyak false positive dari background bazar |
| `switch_area_ratio`, `max_center_jump`, `lost_grace_frames` | tracker.py | Tes dengan 2+ orang lewat bergantian di depan booth |
| `heading_pid` (kp,ki,kd) | controller.py | Mulai dari kp saja, tambah kd kalau turn overshoot/osilasi |

Kalibrasi ini berlaku sama baik kamera nanti tilt-up atau mount ditinggikan,
karena logic-nya berbasis ukuran bbox relatif, bukan geometri sudut kamera.

## Yang belum diselesaikan di kode ini (harus kamu isi)

1. **HexapodInterface.set_motion() / idle_animation()** di main.py masih stub.
   Sambungkan ke fungsi gait/servo yang sudah ada di autonomous.py / NavFSM kamu.
   Di workspace ini, `locomotion.py` ditambahkan untuk mengendalikan Dynamixel
   AX dengan gait tripod, dan `main.py` sekarang mencoba menghubungkan ke
   `locomotion.Hexapod` bila modul tersedia.
2. **Zona demo tertutup**: kode ini tidak menangani safety lantai/kerumunan.
   Itu keputusan operasional (tali pembatas/mat), bukan software.
3. **Model weights**: download yolov5n.pt sebelum hari-H, jangan andalkan
   torch.hub fetch otomatis di venue (kemungkinan tidak ada internet stabil).

## Upgrade opsional (kalau FPS test PyTorch langsung kurang stabil)

Export ke TensorRT via ONNX:
```
python export.py --weights yolov5n.pt --include onnx
# lalu convert onnx -> trt engine pakai trtexec (sudah include di JetPack)
trtexec --onnx=yolov5n.onnx --saveEngine=yolov5n.trt --fp16
```
Ganti isi `PersonDetector.__init__`/`detect()` dengan TensorRT runtime loader,
interface (input frame, output list of dict) tetap sama, jadi tracker.py dan
controller.py tidak perlu diubah.

## Threading (opsional, kalau mau command lebih smooth)

Loop di main.py sekarang synchronous: satu iterasi = capture + inference + kontrol.
Kalau inference jadi bottleneck (device lambat, gait butuh update rate lebih cepat),
pisahkan inference ke thread terpisah yang update `self.current_target` secara
async, sementara loop kontrol utama jalan di rate lebih tinggi membaca target
terakhir yang tersedia (bukan menunggu tiap frame selesai diinferensi).
