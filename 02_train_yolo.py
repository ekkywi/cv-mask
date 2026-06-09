from ultralytics import YOLO
import os

# 1. Inisialisasi Model Arsitektur Ringan
# Menggunakan varian 'nano' sesuai taktik untuk efisiensi perangkat keras
model = YOLO('yolov8n.pt')

# 2. Definisi Path Konfigurasi Data
yaml_path = os.path.abspath('dataset/data.yaml')

if not os.path.exists(yaml_path):
    raise FileNotFoundError("Kritis: File data.yaml tidak ditemukan. Pastikan Anda menjalankan skrip dari dalam folder tugas3_cv_mask.")

print("Memulai proses training YOLOv8-nano...")
print(f"Menggunakan dataset dari: {yaml_path}")

# 3. Eksekusi Training dengan Parameter Terukur
results = model.train(
    data=yaml_path,
    epochs=25,          # Jumlah iterasi pembelajaran. 25 cukup untuk melihat tren akurasi awal.
    imgsz=640,          # Resolusi standar YOLO. Jangan diubah agar rasio deteksi optimal.
    device=0,           # Memaksa PyTorch menggunakan GPU indeks 0 (RTX 3060 Anda), bukan CPU.
    project='runs',     # Folder utama penyimpanan hasil
    name='mask_yolo_v1' # Nama sub-folder untuk eksperimen ini
)

print("Training selesai. Model terbaik (best.pt) dan grafik evaluasi telah disimpan di dalam direktori 'runs/mask_yolo_v1/weights/'.")