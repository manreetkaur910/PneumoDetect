# PneumoDetect: Pneumonia Detection Using Deep Learning

## Project Overview

PneumoDetect is a deep learning-based web application designed to classify chest X-ray images into two categories: **NORMAL** and **PNEUMONIA**.

The project trains and compares five deep learning architectures. The selected ResNet50 model is used in a Flask-based web application to generate predictions. Grad-CAM is also incorporated to provide visual explanations of the model's predictions.

## Objectives

- Develop a deep learning system for pneumonia classification using chest X-ray images.
- Train and evaluate five different deep learning architectures.
- Compare model performance using standard evaluation metrics.
- Deploy the selected model through a Flask web application.
- Use Grad-CAM to visualize image regions contributing to predictions.

## Dataset

**Chest X-Ray Images (Pneumonia) Dataset**

Source: [Kaggle – Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

- Total images: 5,856
- NORMAL images: 1,583
- PNEUMONIA images: 4,273
- Image dimensions: 224 × 224 pixels
- Classification type: Binary classification

The dataset was divided into training, validation and testing sets. The original test set was kept separate during model training.

## Deep Learning Architectures

Five architectures were trained and evaluated:

1. **Xception** – Transfer learning using ImageNet weights.
2. **MobileNetV2** – Transfer learning using ImageNet weights.
3. **ResNet50** – Transfer learning using ImageNet weights.
4. **Custom Residual CNN** – Custom convolutional architecture trained from scratch.
5. **Custom Dilated CNN** – Custom dilated convolutional architecture trained from scratch.

## Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix

### Test Set Performance

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Xception | 89.42% | 87.33% | 97.18% | 91.99% | 96.61% |
| MobileNetV2 | 81.09% | 76.98% | 99.49% | 86.80% | 96.55% |
| ResNet50 | **89.58%** | **86.52%** | **98.72%** | **92.22%** | **97.35%** |
| Custom Residual CNN | 79.97% | 75.93% | 99.49% | 86.13% | 94.86% |
| Custom Dilated CNN | 74.04% | 70.65% | 100.00% | 82.80% | 94.25% |

**Best observed test performance:** ResNet50 achieved 89.58% accuracy, 92.22% F1-score and 97.35% ROC-AUC.

Precision, recall and F1-score are reported for the PNEUMONIA class.

## Technologies Used

- **Programming Language:** Python
- **Deep Learning:** TensorFlow, Keras
- **Data Processing:** NumPy, Pandas
- **Evaluation:** Scikit-learn
- **Image Processing:** OpenCV
- **Visualization:** Matplotlib
- **Backend:** Flask
- **Frontend:** HTML, CSS
- **Development Environments:** Google Colab, Visual Studio Code

## Project Structure

```text
PneumoDetect/
│
├── train.py
├── experiments.py
├── prepare_dataset.py
├── check_dataset.py
├── app.py
│
├── data/
│   └── chest_xray/
│       ├── splits.csv
│       ├── train/
│       ├── val/
│       └── test/
│
├── models/
│   └── resnet50.keras
│
├── results/
│   ├── custom_dilated_cnn_classification_report.txt
│   ├── custom_dilated_cnn_history.csv
│   ├── custom_dilated_cnn_metrics.json
│   ├── custom_dilated_cnn_test_classification_report.txt
│   ├── custom_dilated_cnn_test_metrics.json
│   ├── custom_residual_cnn_classification_report.txt
│   ├── custom_residual_cnn_history.csv
│   ├── custom_residual_cnn_metrics.json
│   ├── custom_residual_cnn_test_classification_report.txt
│   ├── custom_residual_cnn_test_metrics.json
│   ├── mobilenetv2_classification_report.txt
│   ├── mobilenetv2_history.csv
│   ├── mobilenetv2_metrics.json
│   ├── mobilenetv2_test_classification_report.txt
│   ├── mobilenetv2_test_metrics.json
│   ├── model_comparison.csv
│   ├── resnet50_classification_report.txt
│   ├── resnet50_history.csv
│   ├── resnet50_metrics.json
│   ├── resnet50_test_classification_report.txt
│   ├── resnet50_test_metrics.json
│   ├── test_model_comparison.csv
│   ├── xception_classification_report.txt
│   ├── xception_history.csv
│   ├── xception_metrics.json
│   ├── xception_test_classification_report.txt
│   └── xception_test_metrics.json
│
├── templates/
│   └── index.html
│
├── static/
│   └── style.css
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/manreetkaur910/PneumoDetect.git
cd PneumoDetect
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the Dataset and Model

Download the dataset from Kaggle and arrange the image folders according to the paths expected by the project scripts.

The dataset split information is available in:

```text
data/chest_xray/splits.csv
```

The trained ResNet50 model is expected at:

```text
models/resnet50.keras
```

### 5. Run the Application

```bash
python app.py
```

Open the local URL displayed in the terminal to access the PneumoDetect web application.

## Key Features

- Chest X-ray image upload.
- Binary classification into NORMAL and PNEUMONIA.
- Prediction probabilities.
- Grad-CAM visualization.
- Comparison of five deep learning architectures.
- Flask-based web interface.

