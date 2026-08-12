import sys
import os
import shutil

def export_model(imgsz=320):
    try:
        from ultralytics import YOLO
    except ImportError:
        print("\n" + "="*60)
        print("[ERROR] Library 'ultralytics' tidak ditemukan.")
        print("Silakan instal terlebih dahulu menggunakan perintah:")
        print("  pip install ultralytics")
        print("\nJika Anda menjalankannya di Jetson Nano tanpa internet atau terkendala instalasi:")
        print("1. Jalankan skrip ini di PC/Laptop Anda yang memiliki koneksi internet.")
        print("2. Copy file 'yolov8n.onnx' hasil ekspor ke Jetson Nano di folder proyek ini.")
        print("="*60 + "\n")
        return False

    weights_pt = "model/yolov8n.pt"
    
    print(f"[INFO] Memuat model {weights_pt}...")
    model = YOLO(weights_pt)
    
    print(f"[INFO] Mengekspor ke ONNX dengan resolusi {imgsz}x{imgsz} (opset=12)...")
    try:
        # Ekspor ke format ONNX
        path = model.export(format="onnx", imgsz=imgsz, opset=12)
        print(f"[INFO] Ekspor sukses! Output tersimpan di: {path}")
        
        # Salin ke root folder proyek dan ke folder model/
        exported_onnx_name = "yolov8n.onnx"
        os.makedirs("model", exist_ok=True)
        
        # Copy ke model/
        dest_model_dir = os.path.join("model", exported_onnx_name)
        shutil.copy(path, dest_model_dir)
        print(f"[INFO] Menyalin model ke: {dest_model_dir}")
        
        # Copy ke root folder proyek
        shutil.copy(path, exported_onnx_name)
        print(f"[INFO] Menyalin model ke: {exported_onnx_name}")
        return True
    except Exception as e:
        print(f"[ERROR] Gagal melakukan ekspor: {e}")
        return False

if __name__ == "__main__":
    imgsz = 320
    if len(sys.argv) > 1:
        try:
            imgsz = int(sys.argv[1])
        except ValueError:
            print("[WARN] Resolusi input tidak valid. Menggunakan resolusi default 320.")
            
    export_model(imgsz)
