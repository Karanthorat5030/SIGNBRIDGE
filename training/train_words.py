import cv2
import json
import numpy as np
import mediapipe as mp
import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from tqdm import tqdm

# ---------------- CONFIG ----------------

ROOT = Path.home() / "Downloads/archive (6)/Video_Dataset/Video_Dataset"
OUTPUT = Path("dataset/processed/word_landmarks.npz")
MODEL_DIR = Path("models")

FRAMES = 20
EPOCHS = 25
BATCH_SIZE = 32
LR = 0.001

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_DIR.mkdir(exist_ok=True, parents=True)
OUTPUT.parent.mkdir(exist_ok=True, parents=True)

# ---------------- MEDIAPIPE ----------------

mp_hands = mp.solutions.hands

def extract_landmarks(video_path):
    cap = cv2.VideoCapture(str(video_path))

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return None

    indexes = np.linspace(0, total - 1, FRAMES).astype(int)
    sequence = []

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=0,
        min_detection_confidence=0.4,
        min_tracking_confidence=0.4
    ) as hands:

        current = 0
        target = 0

        while target < FRAMES:
            ret, frame = cap.read()

            if not ret:
                break

            if current == indexes[target]:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = hands.process(frame)

                features = np.zeros((2, 21, 3), dtype=np.float32)

                if result.multi_hand_landmarks:
                    for i, hand in enumerate(result.multi_hand_landmarks[:2]):
                        for j, point in enumerate(hand.landmark):
                            features[i, j] = [
                                point.x, point.y, point.z
                            ]

                sequence.append(features.flatten())
                target += 1

            current += 1

    cap.release()

    if len(sequence) == 0:
        return None

    while len(sequence) < FRAMES:
        sequence.append(sequence[-1].copy())

    return np.asarray(sequence[:FRAMES], dtype=np.float32)


# ---------------- DATASET ----------------

def prepare_data():
    if OUTPUT.exists():
        print("Loading cached landmarks...")
        data = np.load(OUTPUT)
        return data["X"], data["y"], data["classes"].tolist()

    classes = sorted([p.name for p in ROOT.iterdir() if p.is_dir()])

    X, y = [], []

    for label, class_name in enumerate(classes):
        videos = list((ROOT / class_name).glob("*.mp4"))

        print(f"\nProcessing {class_name}: {len(videos)} videos")

        for video in tqdm(videos):
            try:
                features = extract_landmarks(video)

                if features is not None:
                    X.append(features)
                    y.append(label)

            except Exception as error:
                print("Skipped:", video.name, error)

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)

    np.savez_compressed(
        OUTPUT,
        X=X,
        y=y,
        classes=np.asarray(classes)
    )

    print("\nExtracted samples:", len(X))
    print("Classes:", len(classes))

    return X, y, classes


# ---------------- LSTM MODEL ----------------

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


# ---------------- TRAINING ----------------

class SignDataset(Dataset):

    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        return self.X[index], self.y[index]


def main():

    print("SIGNBRIDGE WORD RECOGNITION")
    print("Device:", DEVICE)

    X, y, classes = prepare_data()

    print("Dataset shape:", X.shape)

    indices = np.arange(len(y))

    train_idx, test_idx = train_test_split(
        indices,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    train_data = SignDataset(X[train_idx], y[train_idx])
    test_data = SignDataset(X[test_idx], y[test_idx])

    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        pin_memory=torch.cuda.is_available()
    )

    test_loader = DataLoader(
        test_data,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    model = WordLSTM(
        input_size=X.shape[2],
        num_classes=len(classes)
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR
    )

    criterion = nn.CrossEntropyLoss()
    best_accuracy = 0

    for epoch in range(EPOCHS):

        model.train()
        total_loss = 0

        for batch_x, batch_y in train_loader:

            batch_x = batch_x.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            optimizer.zero_grad()

            output = model(batch_x)
            loss = criterion(output, batch_y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        model.eval()

        predictions = []
        actual = []

        with torch.no_grad():

            for batch_x, batch_y in test_loader:

                batch_x = batch_x.to(DEVICE)

                output = model(batch_x)

                predictions.extend(
                    output.argmax(1).cpu().numpy()
                )

                actual.extend(batch_y.numpy())

        accuracy = accuracy_score(actual, predictions)

        print(
            f"Epoch {epoch+1}/{EPOCHS} | "
            f"Loss: {total_loss/len(train_loader):.4f} | "
            f"Accuracy: {accuracy*100:.2f}%"
        )

        if accuracy > best_accuracy:

            best_accuracy = accuracy

            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "classes": classes,
                    "input_size": X.shape[2],
                    "frames": FRAMES,
                    "accuracy": best_accuracy
                },
                MODEL_DIR / "word_model.pth"
            )

    print("\nTRAINING COMPLETED")
    print("Best test accuracy:", round(best_accuracy * 100, 2), "%")

    print(
        classification_report(
            actual,
            predictions,
            labels=list(range(len(classes))),
            target_names=classes,
            zero_division=0
        )
    )

    with open(MODEL_DIR / "word_classes.json", "w") as f:
        json.dump(classes, f, indent=4)


if __name__ == "__main__":
    main()