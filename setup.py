import os
import shutil
import random

def process_and_balance_data():
    raw_dir = "data/raw"
    processed_dir = "data/processed"

    # Kaggle klasörlerini projedeki hedef sınıflarımıza eşliyoruz
    mapping = {
        "SUV": ["SUV"],
        "VAN": ["VAN", "Van", "Minivan"],
        "STATION_WAGON": ["Wagon"],
        "HATCHBACK": ["Hatchback"],
        "SEDAN": ["Sedan"],
        "PICK_UP": ["Pick-Up"]
    }

    # Sınıf dengesini sağlamak için maksimum limit 
    MAX_IMAGES_PER_CLASS = 300

    print("Görseller processed klasörüne kopyalanıyor ve dengeleniyor...")

    for target_class, source_folders in mapping.items():
        target_path = os.path.join(processed_dir, target_class)
        os.makedirs(target_path, exist_ok=True)
        
        all_images = []
        # Tüm alt klasörlerdeki uygun resimleri topla
        for root, dirs, files in os.walk(raw_dir):
            folder_name = os.path.basename(root)
            if folder_name in source_folders:
                for file in files:
                    if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                        all_images.append(os.path.join(root, file))
        
        # Modelin ezberlemesini önlemek için görselleri karıştır
        random.seed(42) # Her çalıştırmada aynı rastgeleliği elde etmek için
        random.shuffle(all_images)
        
        # Sınırı uygula
        selected_images = all_images[:MAX_IMAGES_PER_CLASS]
        
        # Seçilenleri temiz isimlerle hedef klasöre kopyala
        for i, img_path in enumerate(selected_images):
            ext = os.path.splitext(img_path)[1]
            new_name = f"{target_class}_{i+1:04d}{ext}"
            shutil.copy(img_path, os.path.join(target_path, new_name))
            
        print(f"- {target_class}: {len(selected_images)} görsel başarıyla aktarıldı.")

if __name__ == "__main__":
    process_and_balance_data()