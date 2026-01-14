# Recognition-of-Numbers-using-Finger-Abacus
A real-time system that recognizes numbers shown using a finger abacus. Uses MediaPipe for hand tracking and a TensorFlow Lite model to map gestures to numbers. Works efficiently across lighting and hand variations, useful for education and interactive applications.
# 🧮 ABACUS – Hand Gesture Based Number Recognition System

## 📌 Project Overview
**ABACUS** is a real-time hand gesture recognition system that identifies numerical hand signs using **MediaPipe**, **OpenCV**, and **TensorFlow / TensorFlow Lite**.  
The recognized gestures are converted into numbers and can be used to perform arithmetic operations such as **addition and multiplication**.

This project is designed mainly for **educational purposes** and to assist **physically challenged individuals** in learning numbers through intuitive hand gestures.

---

## 🚀 Features
- Real-time hand gesture recognition using webcam  
- Hand keypoint detection with MediaPipe  
- Machine learning–based number classification  
- Optimized TensorFlow Lite model for fast inference  
- Training history and confusion matrix visualization  
- Clean and modular project structure  

---

## 🧠 Technologies Used
- Python  
- OpenCV  
- MediaPipe  
- TensorFlow  
- TensorFlow Lite  
- NumPy  
- Matplotlib  

---

## 📂 Project Structure
ABACUS/
│
├── app.py
├── train.py
│
├── model/
│ └── keypoint_classifier/
│ ├── keypoint.csv
│ ├── keypoint_classifier.keras
│ └── keypoint_classifier.tflite
│
├── confusion_matrix.png
├── training_history.png
├── training_history_cv.png
├── keypoints_samples.png
│
└── README.md

yaml
Copy code

---

## ⚙️ Installation & Setup

### Step 1: Clone the Repository
```bash
git clone <repository-url>
cd ABACUS
Step 2: Install Required Libraries
bash
Copy code
pip install opencv-python mediapipe tensorflow numpy matplotlib
▶️ How to Run the Application
bash
Copy code
python app.py
Webcam will open

Show hand gestures in front of the camera

The recognized number will be displayed on the screen

🏋️ Model Training (Optional)
To retrain the model using your own data:

bash
Copy code
python train.py
This will:

Train the model using keypoint.csv

Save the trained model in .keras and .tflite formats

Generate training and evaluation graphs

📊 Model Evaluation
confusion_matrix.png – Displays classification accuracy

training_history.png – Accuracy and loss curve

training_history_cv.png – Cross-validation performance

