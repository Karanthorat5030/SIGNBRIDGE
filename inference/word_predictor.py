import cv2
import time
import torch
import torch.nn as nn
import numpy as np
import mediapipe as mp

from collections import deque
from pathlib import Path
from threading import RLock


class WordLSTM(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            dropout=0.3
        )

        self.classifier = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        output, _ = self.lstm(x)
        return self.classifier(output[:, -1, :])


class WordPredictor:

    def __init__(self, model_path="models/word_model.pth"):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        model_path = Path(model_path)

        if not model_path.exists():
            raise FileNotFoundError(
                f"Word model not found: {model_path}"
            )

        checkpoint = torch.load(
            model_path,
            map_location=self.device,
            weights_only=True
        )

        self.classes = checkpoint["classes"]
        self.frames = checkpoint["frames"]

        self.model = WordLSTM(
            checkpoint["input_size"],
            len(self.classes)
        )

        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.to(self.device)
        self.model.eval()

        self.sequences = {}
        self.last_seen = {}

        self.lock = RLock()
        self.session_timeout = 1800

        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=0,
            min_detection_confidence=0.4,
            min_tracking_confidence=0.4
        )

        print("SIGNBRIDGE Word Model Loaded")
        print(f"Classes: {len(self.classes)}")
        print(f"Device: {self.device}")

    def _process_frame(self, frame):

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.hands.process(rgb)

        features = np.zeros(
            (2, 21, 3),
            dtype=np.float32
        )

        detected_hands = []

        if result.multi_hand_landmarks:

            for i, hand in enumerate(
                result.multi_hand_landmarks[:2]
            ):

                hand_points = []

                for j, point in enumerate(hand.landmark):

                    coordinates = [
                        float(point.x),
                        float(point.y),
                        float(point.z)
                    ]

                    features[i, j] = coordinates
                    hand_points.append(coordinates)

                handedness = "Unknown"

                if (
                    result.multi_handedness
                    and i < len(result.multi_handedness)
                ):
                    handedness = (
                        result.multi_handedness[i]
                        .classification[0].label
                    )

                detected_hands.append({
                    "handedness": handedness,
                    "landmarks": hand_points
                })

        return features.flatten(), detected_hands

    def extract(self, frame):

        features, _ = self._process_frame(frame)
        return features

    def get_landmarks(self, frame):

        """
        Returns live MediaPipe hand landmarks for the 3D avatar.
        Does not modify the word prediction sequence.
        """

        with self.lock:

            _, detected_hands = self._process_frame(frame)

            return {
                "success": True,
                "hands_detected": len(detected_hands),
                "hands": detected_hands
            }

    def cleanup_sessions(self):

        now = time.monotonic()

        expired = [
            session_id
            for session_id, last_time in self.last_seen.items()
            if now - last_time > self.session_timeout
        ]

        for session_id in expired:
            self.sequences.pop(session_id, None)
            self.last_seen.pop(session_id, None)

    def predict(self, frame, session_id="default"):

        if not session_id:
            session_id = "default"

        with self.lock:

            features = self.extract(frame)

            if session_id not in self.sequences:

                self.sequences[session_id] = deque(
                    maxlen=self.frames
                )

            self.sequences[session_id].append(features)

            self.last_seen[session_id] = time.monotonic()

            if len(self.sequences) % 20 == 0:
                self.cleanup_sessions()

            sequence = self.sequences[session_id]

            if len(sequence) < self.frames:

                return {
                    "label": None,
                    "confidence": 0.0,
                    "ready": False
                }

            data = np.asarray(
                sequence,
                dtype=np.float32
            )

            tensor = torch.tensor(
                data,
                dtype=torch.float32
            ).unsqueeze(0).to(self.device)

            with torch.inference_mode():

                output = self.model(tensor)

                probabilities = torch.softmax(
                    output,
                    dim=1
                )[0]

                confidence, index = probabilities.max(dim=0)

            return {
                "label": self.classes[index.item()],
                "confidence": round(confidence.item(), 4),
                "ready": True
            }

    def reset(self, session_id="default"):

        if not session_id:
            session_id = "default"

        with self.lock:

            self.sequences.pop(session_id, None)
            self.last_seen.pop(session_id, None)

    def close(self):

        with self.lock:

            self.sequences.clear()
            self.last_seen.clear()

            if self.hands:
                self.hands.close()
