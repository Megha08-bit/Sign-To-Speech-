# Real-Time Sign Language → Speech (Mini Project)

This is a *minimal, end-to-end* project for real-time *sign language to speech* using:
- *MediaPipe* Hands for landmark keypoints
- *scikit-learn* (SVC) for classification
- *pyttsx3* for offline text-to-speech
- *OpenCV* for camera and UI

It includes data collection, training, and real-time inference. The default project ships with *30 basic signs*, which you can edit in config.py.

> ⚠ Note: This is a mini project designed for coursework and demos. Real ASL/ISL recognition at production quality needs large, curated datasets and robust temporal models.

---

## 1) Setup

### Python
- Python 3.9–3.12 recommended.

### Install dependencies
```bash
pip install -r requirements.txt