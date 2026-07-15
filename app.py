from flask import Flask, render_template, request, jsonify
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import efficientnet_b2, EfficientNet_B2_Weights
from PIL import Image
import json
import io
from flask import send_from_directory
from flask import send_file
import os

# Flask'a şablonların nerede olduğunu söylüyoruz
app = Flask(__name__, template_folder='app/templates', static_folder='app/static')

# 1. Modeli ve Sınıfları Yükle (Sadece 1 kere çalışır, hızı artırır)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Arayüz {device} üzerinden çalışıyor...")

with open('models/class_names.json', 'r') as f:
    classes = json.load(f)

# Modeli ayağa kaldır
model = efficientnet_b2(weights=EfficientNet_B2_Weights.DEFAULT)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, 8)
model.load_state_dict(torch.load('models/best_model.pth', map_location=device, weights_only=True))
model = model.to(device)
model.eval() # Test moduna al

# Ön işleme adımları (Eğitimdeki Validation ile tamamen aynı olmalı)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/models/<filename>')
def metrik_gorsel_getir(filename):
    # app.py'nin bulunduğu ana dizindeki 'models' klasörünün yolunu buluyoruz
    models_klasoru = os.path.join(app.root_path, 'models')
    
    # İstenen dosyayı o klasörün içinden güvenle web sitesine gönderiyoruz
    return send_from_directory(models_klasoru, filename)

@app.route('/metrikler/<gorsel_adi>')
def metrik_getir(gorsel_adi):
    # İstenen görsele göre dosya adını belirliyoruz
    dosyalar = {
        'accuracy': 'accuracy_graph.png',
        'loss': 'loss_graph.png',
        'confusion': 'confusion_matrix.png'
    }
    
    dosya_yolu = dosyalar.get(gorsel_adi)
    
    # Dosya gerçekten var mı diye kontrol edip web sitesine gönderiyoruz
    if dosya_yolu and os.path.exists(dosya_yolu):
        return send_file(dosya_yolu, mimetype='image/png')
    else:
        return "Görsel bulunamadı. Önce test scriptini çalıştırmalısınız.", 404

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'Görsel yüklenmedi!'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Dosya seçilmedi!'})

    try:
        # Görüntüyü oku ve modelin istediği formata (RGB) çevir
        img = Image.open(file.stream).convert('RGB')
        img_t = transform(img).unsqueeze(0).to(device)
        
        # Tahmin yap
        with torch.no_grad():
            outputs = model(img_t)
            # Çıktıları 0-1 arası olasılıklara (yüzdeye) çevir
            probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        
        # CPU'ya alıp listeye çevir
        probs_list = probabilities.cpu().numpy().tolist()
        pred_idx = torch.argmax(probabilities).item()
        
        return jsonify({
            'prediction': classes[pred_idx],
            'probabilities': probs_list,
            'classes': classes
        })
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True, port=5000)