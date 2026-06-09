import cv2
import glob
import time
import os

# 1. Inisialisasi Model Haar Cascade (Pre-trained)
# Menggunakan XML bawaan OpenCV untuk deteksi wajah frontal
cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
face_cascade = cv2.CascadeClassifier(cascade_path)

# 2. Persiapan Data Uji (Test Data)
# Harus menggunakan dataset 'test' agar adil (YOLO juga belum pernah melihat data ini)
test_dir = os.path.abspath('dataset/test/images')
test_images = glob.glob(os.path.join(test_dir, '*.jpg'))

if not test_images:
    raise FileNotFoundError(f"Kritis: Tidak ada gambar ditemukan di {test_dir}")

print(f"Memulai evaluasi Haar Cascade pada {len(test_images)} gambar uji...")

# Variabel Pelacakan Metrik
total_images = len(test_images)
detected_faces_count = 0
start_time = time.time()

# 3. Proses Inferensi (Single-thread CPU)
for img_path in test_images:
    img = cv2.imread(img_path)
    if img is None:
        continue
        
    # Konversi ke Grayscale (Syarat mutlak algoritma Haar)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Deteksi Wajah
    # scaleFactor dan minNeighbors disetel standar agar seimbang antara sensitivitas dan noise
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    
    # Asumsi kasar untuk evaluasi: Jika mendeteksi minimal 1 bounding box, dihitung berhasil
    if len(faces) > 0:
        detected_faces_count += 1

# 4. Kalkulasi Metrik Kinerja
end_time = time.time()
total_time = end_time - start_time
fps = total_images / total_time
accuracy = (detected_faces_count / total_images) * 100

print("\n" + "="*40)
print("HASIL EVALUASI HAAR CASCADE")
print("="*40)
print(f"Total Gambar Diuji : {total_images}")
print(f"Wajah Terdeteksi   : {detected_faces_count}")
print(f"Gagal Deteksi      : {total_images - detected_faces_count}")
print(f"Akurasi Kasar      : {accuracy:.2f}%")
print(f"Waktu Total        : {total_time:.2f} detik")
print(f"Kecepatan (FPS)    : {fps:.2f} Frame per Detik")
print("="*40)
print("Catatan Analitis: Catat metrik ini untuk dibandingkan dengan hasil validasi YOLO.")