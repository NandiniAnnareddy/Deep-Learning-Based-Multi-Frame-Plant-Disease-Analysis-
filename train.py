import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, random_split
import json
import random
import numpy as np

# ==============================
# Reproducibility
# ==============================
def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

set_seed(42)

# ==============================
# Device
# ==============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ==============================
# Data Augmentation + Normalization
# ==============================
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ==============================
# Load Dataset
# ==============================
full_dataset = datasets.ImageFolder("PlantVillage")

class_names = full_dataset.classes
num_classes = len(class_names)

print("Number of classes:", num_classes)
print("Total images:", len(full_dataset))

with open("class_names.json", "w") as f:
    json.dump(class_names, f)

# Train / Validation Split
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size

train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

train_dataset.dataset.transform = train_transform
val_dataset.dataset.transform = val_transform

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

# ==============================
# Load Pretrained Model
# ==============================
model = models.mobilenet_v2(weights="IMAGENET1K_V1")

# Freeze early layers, fine-tune last blocks
for param in model.features[:-3].parameters():
    param.requires_grad = False

# Improved classifier
model.classifier = nn.Sequential(
    nn.Dropout(0.4),
    nn.Linear(model.last_channel, num_classes)
)

model = model.to(device)

criterion = nn.CrossEntropyLoss()

# IMPORTANT FIX: Train unfrozen layers also
optimizer = optim.Adam(model.parameters(), lr=0.0003)

scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=4, gamma=0.5)

epochs = 12
best_val_accuracy = 0

# ==============================
# Training Loop
# ==============================
for epoch in range(epochs):

    print(f"\nEpoch {epoch+1}/{epochs}")

    # ---- Training ----
    model.train()
    correct_train = 0
    total_train = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        _, predicted = torch.max(outputs, 1)
        total_train += labels.size(0)
        correct_train += (predicted == labels).sum().item()

    train_accuracy = 100 * correct_train / total_train

    # ---- Validation ----
    model.eval()
    correct_val = 0
    total_val = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)

            _, predicted = torch.max(outputs, 1)
            total_val += labels.size(0)
            correct_val += (predicted == labels).sum().item()

    val_accuracy = 100 * correct_val / total_val

    print(f"Train Accuracy: {train_accuracy:.2f}%")
    print(f"Validation Accuracy: {val_accuracy:.2f}%")

    scheduler.step()

    if val_accuracy > best_val_accuracy:
        best_val_accuracy = val_accuracy
        torch.save(model.state_dict(), "best_model.pth")
        print("Best model saved!")

print("\nTraining completed.")
print("Best Validation Accuracy:", best_val_accuracy)