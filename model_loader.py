import torch
import torch.nn as nn
from torchvision import models
import json

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load disease class names
with open("class_names.json", "r") as f:
    class_names = json.load(f)

num_classes = len(class_names)

# Load disease model only
model = models.mobilenet_v2(weights=None)
model.classifier[1] = nn.Linear(model.last_channel, num_classes)

model.load_state_dict(torch.load("best_model.pth", map_location=device))
model.to(device)
model.eval()

def get_model():
    return model

def get_class_names():
    return class_names

def get_device():
    return device