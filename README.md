## Face Emotion Detection System

An end-to-end deep learning project for real-time facial emotion recognition using Convolutional Neural Networks (CNNs) built with TensorFlow/Keras. The system supports training, evaluation, and inference through images, video, or webcam input.

---

## 📁 Repository Structure

```bash
Face_Emotion_Detection_Model/
│
├── emotion_model.py          # Model architecture, preprocessing, and training pipeline
├── main.py                   # Inference script (webcam/image/video-based prediction)
│
├── best_emotion_model.keras  # Best model checkpoint (highest validation accuracy)
├── final_emotion_model.keras # Final trained model
│
├── requirements.txt          # Project dependencies
├── .gitignore                # Ignored files and folders configuration
└── README.md                 # Project documentation
```

---

## 🚀 Getting Started

### 1. Prerequisites
Make sure you have:
- Python 3.8+
- pip installed

---

### 2. Clone the Repository

```bash
git clone https://github.com/RumesaIqbal/Face_emotion_detection_model
cd Face_emotion_detection_model
```

---

### 3. Create Virtual Environment (Recommended)

```bash
# Create virtual environment
python -m venv venv

# Activate it
# Windows:
venv\Scripts\activate

# macOS/Linux:
source venv/bin/activate
```

---

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🛠️ Usage

### 🎯 Run Inference (Webcam / Image / Video)

Run the main application:

```bash
python main.py
```

This will load the trained model and start real-time emotion detection.

---

### 🧠 Train the Model (Optional)

If you want to retrain or modify the model:

```bash
python emotion_model.py
```

⚠️ Make sure your dataset path is correctly configured inside the script.

---

## 🧠 Model Architecture

- Type: Convolutional Neural Network (CNN)
- Framework: TensorFlow / Keras
- Task: Multi-class image classification (Facial Emotion Recognition)

### Emotions Detected:
- Happy 😄
- Sad 😢
- Angry 😡
- Neutral 😐
- Surprise 😲 (if included in dataset)
- Fear 😨 (if included in dataset)

---

## ⚙️ Tech Stack

- Python 3
- TensorFlow / Keras
- OpenCV
- NumPy
- Matplotlib (for training visualization)

---

## 📊 Model Files

- `best_emotion_model.keras` → Best performing model (used for evaluation)
- `final_emotion_model.keras` → Final trained model after training completion

---

## 🚧 Future Improvements

- Add real-time FER (Facial Emotion Recognition) API
- Improve accuracy using transfer learning (ResNet / EfficientNet)
- Deploy using FastAPI / Flask
- Add mobile app integration
- Optimize for edge devices (Raspberry Pi / Jetson Nano)

---

## 👨‍💻 Author

Developed as a deep learning project focused on real-time facial emotion recognition using CNN-based computer vision techniques.
