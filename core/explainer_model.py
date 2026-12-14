import torch
import torch.nn as nn
from torchvision import models
from pathlib import Path
import json

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class AlienCNN(nn.Module):
    def __init__(self, num_classes=4):
        super(AlienCNN, self).__init__()
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(num_features, num_classes)
        self.features = nn.Sequential(*list(self.backbone.children())[:-2])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(num_features, num_classes)

    def forward(self, x):
        features = self.features(x)
        pooled = self.avgpool(features)
        pooled = torch.flatten(pooled, 1)
        output = self.classifier(pooled)
        return output, features


def load_model(models_dir="models"):
    models_path = Path(models_dir)
    with open(models_path / 'metadata.json', 'r') as f:
        metadata = json.load(f)
    model = AlienCNN(num_classes=metadata['num_classes'])
    state_dict = torch.load(models_path / 'alien_classifier_best.pth', map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, metadata
