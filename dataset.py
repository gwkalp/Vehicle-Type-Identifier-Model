import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import os

def get_dataloaders(data_dir="data/processed", batch_size=32):
    # Eğitim için Data Augmentation ve Normalizasyon
    train_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(), # Rastgele yatay çevirme
        transforms.RandomRotation(15),     # 15 dereceye kadar rastgele döndürme
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Doğrulama (Validation) için sadece Boyutlandırma ve Normalizasyon (Augmentation YAPILMAZ)
    val_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Tüm veri setini yükle (Şimdilik val_transforms uyguluyoruz, aşağıda ayıracağız)
    full_dataset = datasets.ImageFolder(root=data_dir, transform=train_transforms)
    
    # %80 Train, %20 Validation olarak ayır
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    # Validation setinin transform'unu ezerek val_transforms yapıyoruz
    val_dataset.dataset.transform = val_transforms

    # DataLoader'ları oluştur
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, full_dataset.classes

if __name__ == "__main__":
    train_loader, val_loader, classes = get_dataloaders()
    print(f"Sınıflar: {classes}")
    print(f"Eğitim batch sayısı: {len(train_loader)}")
    print(f"Doğrulama batch sayısı: {len(val_loader)}")