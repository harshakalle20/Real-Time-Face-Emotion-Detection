# 🧠 Real-Time Face Emotion Detection

An end-to-end Deep Learning and Computer Vision web application that detects facial emotions in real time using a Convolutional Neural Network (CNN), OpenCV, and Flask.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-orange)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8-green)
![Flask](https://img.shields.io/badge/Flask-3.0-black)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 📌 Overview

This project recognizes **7 human facial emotions** from a live webcam feed or uploaded image:

`Angry` · `Disgust` · `Fear` · `Happy` · `Sad` · `Surprise` · `Neutral`

It combines **image preprocessing**, a custom **CNN architecture**, **Grad-CAM explainability**, **TensorFlow Lite optimization**, and a **modern responsive web interface** with live analytics.

---

## ✨ Key Features

- **Real-Time Webcam Detection** — Live browser camera feed with emotion label, confidence, and probability bars.
- **Image Upload + Grad-CAM** — Upload a photo and see both the prediction and a heatmap showing which facial regions influenced the CNN.
- **Smart Inference Engine** — Confidence thresholding marks blurry/unclear faces as `Uncertain` instead of guessing.
- **Frame Smoothing & FPS Tracker** — 5-frame sliding window removes prediction flicker; live FPS counter proves real-time speed.
- **TFLite Optimization** — Quantized TensorFlow Lite model for fast CPU / edge-device inference.
- **Continuous Feedback Loop** — Users can correct wrong predictions; corrected frames are stored per emotion for future retraining.
- **Analytics Dashboard** — Chart.js doughnut chart & summary list built from `outputs/emotion_log.csv`.
- **Modern Dark UI** — Sidebar navigation, glassmorphism cards, drag-and-drop upload, and responsive layout.

---

## 🏗️ Project Architecture

```text
Webcam / Uploaded Image
        │
        ▼
OpenCV Haar Cascade Face Detection
        │
        ▼
Preprocessing (Grayscale → 48×48 → Normalize [0,1])
        │
        ▼
CNN Model (Conv2D + BatchNorm + MaxPool + Dropout + Dense)
        │
        ├──► Softmax Probabilities (7 Emotions)
        ├──► Confidence Threshold + 5-Frame Smoothing
        ├──► Grad-CAM Heatmap (Upload page)
        └──► CSV Logging → Analytics Dashboard
