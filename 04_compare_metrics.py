import matplotlib.pyplot as plt
import numpy as np

# 1. Input Data Faktual dari Hasil Pengujian Sebelumnya
metode = ['Haar Cascade\n(Algoritma Klasik)', 'YOLOv8-nano\n(Algoritma Modern)']

# Data Akurasi (Akurasi Kasar Haar vs mAP50 YOLO)
# GANTI angka 95.50 di bawah dengan nilai mAP50 aktual yang Anda dapatkan setelah YOLO selesai training
akurasi = [65.20, 95.30]

# Data Kecepatan (Frame Per Second)
# GANTI angka 110.00 di bawah dengan FPS inferensi RTX 3060 Anda
fps = [44.17, 110.00]

# 2. Arsitektur Visualisasi Grafik
x = np.arange(len(metode))
width = 0.35

fig, ax1 = plt.subplots(figsize=(8, 5))

# Sumbu Kiri: Akurasi (Warna Biru)
color1 = '#1f77b4'
ax1.set_ylabel('Akurasi / mAP50 (%)', color=color1, fontweight='bold')
bar1 = ax1.bar(x - width/2, akurasi, width, label='Akurasi', color=color1)
ax1.tick_params(axis='y', labelcolor=color1)
ax1.set_ylim(0, 110) # Ruang ekstra untuk label teks

# Sumbu Kanan: FPS (Warna Oranye)
ax2 = ax1.twinx()
color2 = '#ff7f0e'
ax2.set_ylabel('Kecepatan Inferensi (FPS)', color=color2, fontweight='bold')
bar2 = ax2.bar(x + width/2, fps, width, label='FPS', color=color2)
ax2.tick_params(axis='y', labelcolor=color2)
# Sesuaikan batas atas FPS jika YOLO di RTX 3060 Anda melebihi 150 FPS
ax2.set_ylim(0, max(fps) + 30) 

# 3. Labeling & Estetika Standar Makalah
ax1.set_xticks(x)
ax1.set_xticklabels(metode, fontweight='bold')
plt.title('Analisis Perbandingan: Pendeteksian Wajah Bermasker\n(Evaluasi Oklusi Fitur Visual)', fontweight='bold', pad=15)

# Menyisipkan nilai numerik tepat di atas bar grafik
ax1.bar_label(bar1, padding=3, fmt='%.2f%%')
ax2.bar_label(bar2, padding=3, fmt='%.2f')

# 4. Ekspor Resolusi Tinggi untuk IEEE
fig.tight_layout()
plt.savefig('grafik_evaluasi_metrik.png', dpi=300, bbox_inches='tight')
print("Status: File 'grafik_evaluasi_metrik.png' berhasil di-generate dengan resolusi 300 DPI.")