import os
import zipfile
import yaml

zip_path = 'Mask.v1i.yolov8.zip'
extract_dir = 'dataset'

# 1. Proses Ekstraksi
if not os.path.exists(zip_path):
    raise FileNotFoundError(f"Kritis: File {zip_path} tidak ditemukan di direktori saat ini.")

print(f"Mengekstrak {zip_path} ke folder '{extract_dir}'...")
with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_dir)
print("Ekstraksi berhasil.")

# 2. Kalibrasi Path data.yaml
yaml_path = os.path.join(extract_dir, 'data.yaml')

if not os.path.exists(yaml_path):
    raise FileNotFoundError("Kritis: data.yaml tidak ditemukan di dalam hasil ekstraksi.")

with open(yaml_path, 'r') as file:
    config_data = yaml.safe_load(file)

# Mengambil absolute path dari sistem Ubuntu Anda
absolute_dataset_path = os.path.abspath(extract_dir)

# Menimpa konfigurasi agar tidak terjadi error directory not found saat YOLO berjalan
config_data['path'] = absolute_dataset_path
config_data['train'] = 'train/images'
config_data['val'] = 'valid/images'

if os.path.exists(os.path.join(extract_dir, 'test', 'images')):
    config_data['test'] = 'test/images'

with open(yaml_path, 'w') as file:
    yaml.dump(config_data, file, default_flow_style=False)

print(f"Status: File data.yaml berhasil dikalibrasi ke {absolute_dataset_path}")