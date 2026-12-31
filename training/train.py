import argparse
import json
import pathlib
import random
import sys
import time

import torch
import torchvision
from torch import nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))

from training.data import (
    scan,
    split,
    TRAIN_TF,
    EVAL_TF,
    MEAN,
    STD
)


class SignDataset(Dataset):

    def __init__(self, items, transform):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, label = self.items[index]

        with Image.open(path) as image:
            image = image.convert("RGB")

        return self.transform(image), label


def run_epoch(model, loader, device, optimizer=None, scaler=None):

    training = optimizer is not None
    model.train(training)

    total_loss = 0
    correct = 0
    total = 0

    all_true = []
    all_pred = []

    for images, labels in loader:

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):

            with torch.autocast(
                device_type="cuda",
                enabled=(device.type == "cuda")
            ):

                outputs = model(images)

                loss = nn.functional.cross_entropy(
                    outputs,
                    labels
                )

            if training:

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        predictions = outputs.argmax(dim=1)

        total_loss += loss.item() * labels.size(0)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        all_true.extend(labels.cpu().tolist())
        all_pred.extend(predictions.cpu().tolist())

    return (
        total_loss / max(1, total),
        correct / max(1, total),
        all_true,
        all_pred
    )


def calculate_metrics(names, true, pred):

    size = len(names)

    matrix = [[0] * size for _ in range(size)]

    for actual, predicted in zip(true, pred):
        matrix[actual][predicted] += 1

    per_class = {}

    for i, name in enumerate(names):

        tp = matrix[i][i]

        predicted_total = sum(
            matrix[row][i] for row in range(size)
        )

        actual_total = sum(matrix[i])

        precision = tp / max(1, predicted_total)
        recall = tp / max(1, actual_total)

        f1 = (
            2 * precision * recall /
            max(1e-9, precision + recall)
        )

        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1_score": f1
        }

    accuracy = sum(
        matrix[i][i] for i in range(size)
    ) / max(1, len(true))

    macro_f1 = sum(
        value["f1_score"]
        for value in per_class.values()
    ) / size

    return {
        "test_accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion_matrix": matrix
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        default="dataset/raw/indian"
    )

    parser.add_argument(
        "--out",
        default="models"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=15
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=32
    )

    parser.add_argument(
        "--no-pretrained",
        action="store_true"
    )

    args = parser.parse_args()

    if args.epochs < 1 or args.batch < 1:
        sys.exit("Epochs and batch size must be positive.")

    random.seed(42)
    torch.manual_seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    torch.backends.cudnn.benchmark = True

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nSIGNBRIDGE TRAINING")
    print("===================")
    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    classes, stats = scan(args.data)

    if len(classes) != 35:
        sys.exit("Expected exactly 35 classes.")

    print("\nDataset Statistics:")
    print(json.dumps(stats, indent=2))

    names, datasets = split(classes)

    for name in ("train", "val", "test"):
        if not datasets[name]:
            sys.exit(f"{name} dataset is empty.")

    print("\nDataset Split:")
    for name, items in datasets.items():
        print(f"{name}: {len(items)}")

    train_loader = DataLoader(
        SignDataset(datasets["train"], TRAIN_TF),
        batch_size=args.batch,
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda"
    )

    val_loader = DataLoader(
        SignDataset(datasets["val"], EVAL_TF),
        batch_size=args.batch,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda"
    )

    test_loader = DataLoader(
        SignDataset(datasets["test"], EVAL_TF),
        batch_size=args.batch,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda"
    )

    weights = (
        None if args.no_pretrained
        else torchvision.models.ResNet18_Weights.DEFAULT
    )

    print("\nLoading ResNet18...")

    model = torchvision.models.resnet18(weights=weights)

    if weights is not None:

        for parameter in model.parameters():
            parameter.requires_grad = False

    model.fc = nn.Linear(
        model.fc.in_features,
        len(names)
    )

    if weights is not None:
        for parameter in model.layer4.parameters():
            parameter.requires_grad = True

    model = model.to(device)

    optimizer = torch.optim.AdamW(
        filter(
            lambda p: p.requires_grad,
            model.parameters()
        ),
        lr=0.0003,
        weight_decay=0.0001
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        patience=2,
        factor=0.3
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=device.type == "cuda"
    )

    output_dir = pathlib.Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)

    best_loss = float("inf")
    patience = 4
    waiting = 0
    history = []

    checkpoint_path = output_dir / "best_model.pth"

    print("\nStarting Training...\n")

    for epoch in range(args.epochs):

        start = time.perf_counter()

        train_loss, train_acc, _, _ = run_epoch(
            model,
            train_loader,
            device,
            optimizer,
            scaler
        )

        val_loss, val_acc, _, _ = run_epoch(
            model,
            val_loader,
            device
        )

        scheduler.step(val_loss)

        record = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "seconds": time.perf_counter() - start
        }

        history.append(record)

        print(json.dumps(record, indent=2))

        if val_loss < best_loss:

            best_loss = val_loss
            waiting = 0

            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "classes": names,
                    "architecture": "resnet18",
                    "input_size": 224,
                    "mean": MEAN,
                    "std": STD,
                    "epoch": epoch + 1,
                    "best_val_loss": best_loss
                },
                checkpoint_path
            )

            print("Best model checkpoint saved.")

        else:

            waiting += 1

            if waiting >= patience:
                print("Early stopping triggered.")
                break

    print("\nLoading best checkpoint...")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint["state_dict"])

    print("\nEvaluating test dataset...")

    test_loss, test_acc, true, pred = run_epoch(
        model,
        test_loader,
        device
    )

    metrics = calculate_metrics(names, true, pred)

    metrics["test_loss"] = test_loss
    metrics["history"] = history

    if device.type == "cuda":
        torch.cuda.synchronize()

    dummy = torch.zeros(
        1, 3, 224, 224,
        device=device
    )

    model.eval()

    with torch.no_grad():

        for _ in range(10):
            model(dummy)

        if device.type == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()

        for _ in range(50):
            model(dummy)

        if device.type == "cuda":
            torch.cuda.synchronize()

    metrics["inference_ms"] = (
        (time.perf_counter() - start) / 50
    ) * 1000

    mapping = {
        str(i): label
        for i, label in enumerate(names)
    }

    (output_dir / "class_mapping.json").write_text(
        json.dumps(mapping, indent=2)
    )

    (output_dir / "model_config.json").write_text(
        json.dumps(
            {
                "architecture": "resnet18",
                "input_size": 224,
                "mean": MEAN,
                "std": STD,
                "classes": names
            },
            indent=2
        )
    )

    (output_dir / "evaluation_metrics.json").write_text(
        json.dumps(metrics, indent=2)
    )

    print("\nTRAINING COMPLETED")
    print("===================")
    print("Test Accuracy:", round(test_acc * 100, 2), "%")
    print("Macro F1:", round(metrics["macro_f1"], 4))
    print("Inference:", round(metrics["inference_ms"], 2), "ms")
    print("Model:", checkpoint_path.resolve())


if __name__ == "__main__":
    main()