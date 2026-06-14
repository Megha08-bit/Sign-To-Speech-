# 🤟 Real-Time Sign Language to Speech Translator

A real-time Sign Language to Speech Translator that uses Computer Vision and Machine Learning to recognize hand gestures and convert them into spoken words. This project aims to bridge the communication gap between sign language users and non-sign language users.

---

## 📌 Features

- Real-time hand gesture detection using webcam
- Sign language recognition using Machine Learning
- Converts recognized signs into text
- Text-to-Speech (TTS) output
- Easy-to-use interface
- Fast and efficient prediction system

---

## 🛠️ Technologies Used

- Python
- OpenCV
- MediaPipe
- NumPy
- Scikit-Learn
- Joblib
- Pyttsx3 (Text-to-Speech)

---

## 📂 Project Structure

```text
Sign-to-Speech/
│
├── samples/                 # Dataset samples
├── src/                     # Source files
├── __pycache__/             # Python cache
│
├── collect.py               # Collect training data
├── train.py                 # Train ML model
├── realtime.py              # Real-time prediction
├── test_speaker.py          # Test speech output
├── test_tts_basic.py        # Basic TTS testing
├── check_model.py           # Verify trained model
├── config.py                # Configuration settings
├── model.joblib             # Trained model
├── meta.json                # Model metadata
├── requirements.txt         # Dependencies
└── README.md                # Project documentation
```

---

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/PunyaPY2004/Sign-to-Speech.git
cd Sign-to-Speech
```

### 2. Create Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows**

```bash
venv\Scripts\activate
```

**Linux/Mac**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🚀 How to Run

### Step 1: Collect Dataset

```bash
python collect.py
```

### Step 2: Train the Model

```bash
python train.py
```

### Step 3: Start Real-Time Translation

```bash
python realtime.py
```

Show sign language gestures in front of the webcam and the system will:

1. Detect the hand gesture
2. Predict the corresponding sign
3. Convert it into text
4. Speak the output using Text-to-Speech

---

## 🧠 Working Principle

1. Webcam captures live video.
2. MediaPipe extracts hand landmarks.
3. Feature vectors are generated from landmark coordinates.
4. Trained Machine Learning model predicts the sign.
5. Predicted text is converted to speech using TTS.

---

## 📸 Sample Workflow

```text
Sign Gesture
      ↓
Hand Detection
      ↓
Feature Extraction
      ↓
ML Prediction
      ↓
Text Output
      ↓
Speech Output
```

---

## 🎯 Applications

- Communication assistance for hearing and speech-impaired individuals
- Educational tools for learning sign language
- Human-computer interaction systems
- Accessibility solutions

---

## 🔮 Future Enhancements

- Support for full sign language sentences
- Deep Learning-based recognition
- Mobile application integration
- Multi-language speech output
- Cloud-based deployment

---

## 👨‍💻 Author

GitHub: https://github.com/PunyaPY2004

---

## 📜 License

This project is developed for educational and academic purposes.

Feel free to use and modify it for learning and research.

---

⭐ If you found this project useful, consider giving it a star on GitHub.
