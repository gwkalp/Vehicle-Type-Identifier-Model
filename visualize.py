import json
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import torch
from torch import nn
from torchvision.models import efficientnet_b2, EfficientNet_B2_Weights
from sklearn.metrics import confusion_matrix
from dataset import get_dataloaders

def plot_history(history_file='models/history.json'):
    with open(history_file, 'r') as f:
        history = json.load(f)

    epochs = range(1, len(history['train_loss']) + 1)

    # 1. Eğitim ve Doğrulama Kaybı (Loss) Grafiği
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, history['train_loss'], label='Training Loss', marker='o', linewidth=2)
    plt.plot(epochs, history['val_loss'], label='Validation Loss', marker='o', linewidth=2)
    plt.title('Training & Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig('models/loss_graph.png', dpi=300, bbox_inches='tight')
    plt.show()

    # 2. Eğitim ve Doğrulama Doğruluğu (Accuracy) Grafiği
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, history['train_acc'], label='Training Accuracy', marker='o', linewidth=2)
    plt.plot(epochs, history['val_acc'], label='Validation Accuracy', marker='o', linewidth=2)
    plt.title('Training & Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig('models/accuracy_graph.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_confusion_matrix(model_path='models/best_model.pth', classes_file='models/class_names.json'):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Sınıf isimlerini yükle
    with open(classes_file, 'r') as f:
        classes = json.load(f)
    num_classes = len(classes)

    # En iyi modeli oluştur ve ağırlıklarını yükle
  
    model = efficientnet_b2(weights=EfficientNet_B2_Weights.DEFAULT)
    
    # Modelin son sınıflandırma katmanını bizim sınıf sayımıza göre değiştiriyoruz
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 8)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model = model.to(device)
    model.eval()

    # Doğrulama (Validation) verisini yükle
    _, val_loader, _ = get_dataloaders(batch_size=32)

    all_preds = []
    all_labels = []

    print("Doğrulama seti üzerinde matris hesaplanıyor, lütfen bekleyin...")
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # Normalized Confusion Matrix hesapla
    cm = confusion_matrix(all_labels, all_preds, normalize='true')

    # Heatmap (Isı haritası) çizdir
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='.2f', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    plt.title('Normalized Confusion Matrix')
    plt.xlabel('Tahmin Edilen Sınıf')
    plt.ylabel('Gerçek Sınıf')
    
    # Yazıların birbirine girmemesi için döndürüyoruz
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('models/confusion_matrix.png', dpi=300)
    plt.show()

if __name__ == "__main__":
    plot_history()
    plot_confusion_matrix()