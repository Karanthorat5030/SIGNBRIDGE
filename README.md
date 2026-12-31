# SIGNBRIDGE
### AI-Powered Indian Sign Language Recognition and Communication System

SIGNBRIDGE is an AI-powered application designed to bridge the communication gap between deaf or hard-of-hearing individuals and people unfamiliar with Indian Sign Language (ISL).

It uses computer vision and deep learning to recognize hand gestures and convert them into readable text, helping make communication more accessible and inclusive.

## Key Features

- **Alphabet Recognition:** Recognizes ISL alphabet gestures (A–Z).
- **Number Recognition:** Recognizes number gestures (1–9).
- **Word Recognition:** Uses a deep learning model to recognize trained ISL word gestures.
- **Real-Time Webcam Detection:** Captures live video and processes hand gestures.
- **Sentence Builder:** Combines recognized signs into sentences.
- **Text-to-Speech:** Converts generated text into speech.
- **Speech-to-Text:** Supports voice input through browser speech recognition.
- **3D Hand Visualization:** Displays a real-time skeletal hand representation using Three.js.
- **Confidence Score:** Displays model prediction confidence.
- **Prediction History:** Stores recognition activity for review.
- **Analytics Dashboard:** Provides an overview of recognition activity.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Backend | Flask |
| Deep Learning | PyTorch |
| Image Classification | ResNet18 |
| Sequence Recognition | LSTM |
| Computer Vision | OpenCV |
| Hand Tracking | MediaPipe |
| Frontend | HTML, CSS, JavaScript |
| 3D Visualization | Three.js |
| Database | SQLite |
| Speech Features | Web Speech API |

## System Architecture

```text
        Webcam / Image Input
                |
                v
         OpenCV Processing
                |
                v
         MediaPipe Detection
                |
                v
        Hand Landmark Extraction
                |
          +-----+------+
          |            |
          v            v
    ResNet18 Model   LSTM Model
    Alphabet/Number  Word Recognition
          |            |
          +-----+------+
                |
                v
        Prediction & Confidence
                |
                v
         Text / Sentence Output
                |
          +-----+------+
          |            |
          v            v
      Text-to-Speech  Dashboard
```

## Project Structure

```text
SIGNBRIDGE/
│
├── app.py
├── requirements.txt
├── README.md
│
├── inference/
│   ├── __init__.py
│   ├── predictor.py
│   └── word_predictor.py
│
├── models/
│   ├── best_model.pth
│   ├── word_model.pth
│   ├── class_mapping.json
│   ├── word_classes.json
│   ├── model_config.json
│   └── evaluation_metrics.json
│
├── templates/
│   └── index.html
│
├── training/
│   ├── data.py
│   ├── train.py
│   ├── train_words.py
│   ├── evaluate.py
│   └── download_dataset.py
│
├── tests/
│   └── test_all.py
│
└── .gitignore
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Karanthorat5030/SIGNBRIDGE.git
cd SIGNBRIDGE
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Activate the Environment

**Windows:**

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
python app.py
```

### 6. Open in Browser

```text
http://127.0.0.1:5000
```

Allow webcam access when prompted.

## Machine Learning Models

### Alphabet and Number Recognition
- Architecture: ResNet18
- Framework: PyTorch
- Recognizes 26 alphabet classes and 9 number classes.

### Word Recognition
- Architecture: LSTM
- Framework: PyTorch
- Uses sequential hand landmark features.
- Processes temporal gesture information using 20 frames and 126 landmark features per frame.

## Requirements

- Python 3.10 or compatible version supported by the installed dependencies.
- Webcam for real-time recognition.
- Internet connection for externally hosted frontend libraries.
- Modern browser (Google Chrome recommended).

## Current Limitations

- Recognition performance depends on lighting, camera quality, hand positioning, and gesture execution.
- Word recognition is limited to the vocabulary represented in the trained dataset.
- Sentence building combines recognized outputs; it does not yet provide complete ISL grammar translation.
- Browser speech recognition support depends on browser compatibility.
- Model confidence is not a guarantee of real-world prediction accuracy.

## Future Enhancements

- Expand the ISL vocabulary.
- Improve recognition accuracy with more diverse datasets.
- Develop continuous sign language recognition.
- Implement ISL grammar-aware sentence translation.
- Improve 3D hand visualization.
- Add multilingual speech output.
- Explore mobile application integration.

## Project Information

**Project Name:** SIGNBRIDGE  
**Domain:** Artificial Intelligence, Deep Learning and Computer Vision  
**Application:** Indian Sign Language Recognition and Communication

**Developed by:** Karan C. Thorat and Rohan Mahadev Bansode

**Project Guide:** Dr. Varsha P. Gaikwad

**Institution:** Government College of Engineering, Kolhapur

---

*SIGNBRIDGE aims to make communication more accessible through Artificial Intelligence and technology.*

## ?? Live Demo

Try SIGNBRIDGE here: https://signbridge-1-vtyg.onrender.com

