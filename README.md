# Vehicle Type Identifier

Classifies a car photo into one of 8 body types with a fine-tuned EfficientNet-B2, and serves the model through a small Flask web page where you upload an image and get the prediction.

**Classes:** open-wheel (`ACIK_TEKERLEKLI`), hatchback, micro, pick-up, sedan, station wagon, SUV, van

## How it works

| Step | File | Details |
| --- | --- | --- |
| Data preparation | `setup.py` | Maps Kaggle dataset folders to the target classes and caps each class at 300 images to keep the classes balanced |
| Data loading | `dataset.py` | 80/20 train/validation split and torchvision transforms |
| Training | `train.py` | EfficientNet-B2 with ImageNet weights, Adam (lr 0.001), batch size 32, up to 15 epochs, early stopping when validation loss stops improving for 3 epochs |
| Evaluation | `visualize.py` | Loss and accuracy curves, confusion matrix |
| Demo | `app.py` | Flask page: upload a photo, get the class and per-class probabilities; also shows the training charts |

## Results

Best validation accuracy: **~79 %** (training accuracy reached ~97 %).

The gap between training and validation accuracy shows the model overfits the small, balanced dataset (about 300 images per class). Next steps would be stronger augmentation, freezing more of the backbone, and more data per class.

## Run

```sh
pip install -r requirements.txt
python setup.py      # prepare data/processed from the raw Kaggle data in data/raw
python train.py      # train and save the model under models/
python app.py        # web demo at http://localhost:5000
```

## Stack

Python · PyTorch · torchvision (EfficientNet-B2) · scikit-learn · matplotlib / seaborn · Flask
