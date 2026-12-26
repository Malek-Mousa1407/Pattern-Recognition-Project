
import json
from pathlib import Path

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torchvision import datasets, models
from torchvision.models import ResNet18_Weights
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay,
    confusion_matrix
)


# Configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 32
METRICS_DIR = Path("metrics")

METRICS_DIR.mkdir(exist_ok=True)


# Load saved model
checkpoint = torch.load(
    "best_resnet18.pt",
    map_location=DEVICE,
    weights_only=True
)

class_names = checkpoint["class_names"]

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(class_names))

model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(DEVICE)
model.eval()


# Load test dataset
weights = ResNet18_Weights.DEFAULT

test_data = datasets.ImageFolder(
    "data/test",
    transform=weights.transforms()
)

assert test_data.classes == class_names, "Test classes do not match training classes"

test_loader = DataLoader(
    test_data,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# Make predictions
y_true, y_pred = [], []

with torch.inference_mode():
    for images, labels in test_loader:

        outputs = model(images.to(DEVICE))
        predictions = outputs.argmax(dim=1)

        y_true.extend(labels.tolist())
        y_pred.extend(predictions.cpu().tolist())


# Calculate performance metrics
accuracy = accuracy_score(y_true, y_pred)

report = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    output_dict=True,
    zero_division=0
)


# Save metrics to JSON
metrics = {
    "accuracy": float(accuracy),
    "classification_report": report,
    "total_test_images": len(y_true)
}

with open(METRICS_DIR / "metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)


# Generate and save confusion matrix
cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(len(class_names)))
)

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
).plot(cmap="Blues", xticks_rotation=45)

plt.title("Animal Classification - Confusion Matrix")
plt.tight_layout()
plt.savefig(METRICS_DIR / "confusion_matrix.png", dpi=200)
plt.close()


# Print results
print(f"\nTest Accuracy: {accuracy:.4f}")

print("\nClassification Report:")
print(classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    digits=4,
    zero_division=0
))

print(f"\nMetrics saved to: {METRICS_DIR / 'metrics.json'}")
print(f"Confusion matrix saved to: {METRICS_DIR / 'confusion_matrix.png'}")
