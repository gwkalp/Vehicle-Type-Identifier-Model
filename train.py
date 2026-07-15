from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.models import efficientnet_b2, EfficientNet_B2_Weights
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import json
import os
from dataset import get_dataloaders

def train_model():
    # 1. Cihaz Ayarı (GPU varsa GPU, yoksa CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Eğitim şu cihazda yapılacak: {device}")

    # 2. Veriyi Yükle
    train_loader, val_loader, classes = get_dataloaders(batch_size=32)
    num_classes = len(classes)
    print(f"Eğitime giren sınıf sayısı: {num_classes}")

    # 3. Modeli Oluştur (Transfer Learning)
    # Önceden eğitilmiş MobileNetV2'yi indiriyoruz
    model = efficientnet_b2(weights=EfficientNet_B2_Weights.DEFAULT)
    
    # Modelin son sınıflandırma katmanını bizim sınıf sayımıza göre değiştiriyoruz
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 8)
    model = model.to(device)

    # 4. Kayıp Fonksiyonu ve Optimizasyon
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # 5. Eğitim Parametreleri ve Early Stopping 
    epochs = 15
    patience = 3 # 3 epoch boyunca Val Loss düşmezse eğitimi durdur
    best_val_loss = float('inf')
    epochs_no_improve = 0
    
    # Grafikler için geçmişi tutacağımız sözlük
    history = {
        'train_loss': [], 'val_loss': [],
        'train_acc': [], 'val_acc': []
    }

    print("Eğitim başlıyor...")
    
    for epoch in range(epochs):
        # --- EĞİTİM (TRAIN) FAZI ---
        model.train()
        running_loss = 0.0
        train_preds, train_labels = [], []

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            
            train_preds.extend(preds.cpu().numpy())
            train_labels.extend(labels.cpu().numpy())

        epoch_train_loss = running_loss / len(train_loader)
        epoch_train_acc = accuracy_score(train_labels, train_preds)

        # --- DOĞRULAMA (VALIDATION) FAZI ---
        model.eval()
        val_loss = 0.0
        val_preds, val_labels = [], []

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, preds = torch.max(outputs, 1)
                
                val_preds.extend(preds.cpu().numpy())
                val_labels.extend(labels.cpu().numpy())

        epoch_val_loss = val_loss / len(val_loader)
        
        # Metriklerin Hesaplanması (Macro Average) [cite: 27]
        epoch_val_acc = accuracy_score(val_labels, val_preds)
        val_f1 = f1_score(val_labels, val_preds, average='macro', zero_division=0)
        val_precision = precision_score(val_labels, val_preds, average='macro', zero_division=0)
        val_recall = recall_score(val_labels, val_preds, average='macro', zero_division=0)

        # Geçmişe kaydet
        history['train_loss'].append(epoch_train_loss)
        history['val_loss'].append(epoch_val_loss)
        history['train_acc'].append(epoch_train_acc)
        history['val_acc'].append(epoch_val_acc)

        print(f"Epoch {epoch+1}/{epochs} | "
              f"Train Loss: {epoch_train_loss:.4f} Acc: {epoch_train_acc:.4f} | "
              f"Val Loss: {epoch_val_loss:.4f} Acc: {epoch_val_acc:.4f} F1: {val_f1:.4f}")

        # Early Stopping ve Model Kaydetme
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            epochs_no_improve = 0
            # Sadece model ağırlıklarını (state_dict) kaydediyoruz, bu sayede boyut çok küçük (yaklaşık 10-15 MB) olacak.
            torch.save(model.state_dict(), 'models/best_model.pth')
            print("  --> Yeni en iyi model kaydedildi!")
        else:
            epochs_no_improve += 1
            if epochs_no_improve == patience:
                print(f"Early stopping tetiklendi! Eğitim durduruluyor. (Patience: {patience})")
                break

    # Eğitim geçmişini kaydet (Grafikler için lazım olacak)
    with open('models/history.json', 'w') as f:
        json.dump(history, f)
        
    # Sınıf isimlerini kaydet (Arayüzde tahmin yaparken lazım olacak)
    with open('models/class_names.json', 'w') as f:
        json.dump(classes, f)

    print("Eğitim tamamlandı. Model ve geçmiş 'models/' klasörüne kaydedildi.")

if __name__ == "__main__":
    train_model()