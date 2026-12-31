import json
import pathlib
import time

import torch
import torchvision
from PIL import Image

from training.data import EVAL_TF


class Predictor:

    def __init__(self, folder="models"):

        self.folder = pathlib.Path(folder)

        checkpoint_path = self.folder / "best_model.pth"
        mapping_path = self.folder / "class_mapping.json"

        if not checkpoint_path.exists():
            raise FileNotFoundError("Trained model not found.")

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=True
        )

        self.names = self.checkpoint["classes"]

        self.model = torchvision.models.resnet18(weights=None)

        self.model.fc = torch.nn.Linear(
            self.model.fc.in_features,
            len(self.names)
        )

        self.model.load_state_dict(
            self.checkpoint["state_dict"]
        )

        self.model.to(self.device)
        self.model.eval()

        self.mapping = json.loads(mapping_path.read_text())

        # ALPHABET MODE: A-Z ONLY
        self.alphabet_classes = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

        # NUMBER MODE: 1-9 ONLY
        self.number_classes = [
            str(i) for i in range(1, 10)
        ]

        self.hands = None

        try:
            import mediapipe as mp

            self.hands = mp.solutions.hands.Hands(
                static_image_mode=True,
                max_num_hands=1,
                min_detection_confidence=0.5
            )

        except Exception as error:
            print("MediaPipe unavailable:", error)

        self.class_indices = {
            name: index
            for index, name in enumerate(self.names)
        }

        print("SIGNBRIDGE Predictor loaded.")
        print("Device:", self.device)
        print("Total classes:", len(self.names))
        print("Alphabet classes:", len(self.alphabet_classes))
        print("Number classes:", len(self.number_classes))

    def predict(self, img, crop=False, mode="alphabet"):

        start = time.perf_counter()

        if not isinstance(img, Image.Image):
            raise ValueError("Expected a PIL image.")

        if mode not in ("alphabet", "number"):
            raise ValueError("Mode must be alphabet or number.")

        img = img.convert("RGB")

        box = None

        if crop and self.hands is not None:

            import numpy as np

            result = self.hands.process(np.asarray(img))

            if result.multi_hand_landmarks:

                landmarks = result.multi_hand_landmarks[0]

                xs = [p.x for p in landmarks.landmark]
                ys = [p.y for p in landmarks.landmark]

                width, height = img.size

                left = max(0, min(xs) - 0.08)
                top = max(0, min(ys) - 0.08)

                right = min(1, max(xs) + 0.08)
                bottom = min(1, max(ys) + 0.08)

                box = [left, top, right, bottom]

                img = img.crop((
                    int(left * width),
                    int(top * height),
                    int(right * width),
                    int(bottom * height)
                ))

            else:

                return {
                    "label": None,
                    "confidence": 0.0,
                    "box": None,
                    "ms": round(
                        (time.perf_counter() - start) * 1000, 2
                    )
                }

        tensor = EVAL_TF(img).unsqueeze(0).to(self.device)

        with torch.inference_mode():

            output = self.model(tensor)

            probabilities = torch.softmax(output, dim=1)[0]

            # MODE-WISE CLASS FILTERING
            if mode == "alphabet":
                allowed_classes = self.alphabet_classes

            elif mode == "number":
                allowed_classes = self.number_classes

            else:
                raise ValueError("Invalid recognition mode.")

            valid_indices = [
                self.class_indices[name]
                for name in allowed_classes
                if name in self.class_indices
            ]

            if not valid_indices:
                raise RuntimeError(
                    f"No valid classes found for {mode} mode."
                )

            selected = probabilities[valid_indices]

            confidence, selected_index = selected.max(dim=0)

            index = valid_indices[selected_index.item()]

        elapsed = (time.perf_counter() - start) * 1000

        return {
            "label": self.names[index],
            "confidence": round(confidence.item(), 4),
            "box": box,
            "ms": round(elapsed, 2)
        }