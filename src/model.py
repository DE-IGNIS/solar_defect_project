import torch.nn as nn
from torchvision import models

from src.config import MODEL_NAME, NUM_CLASSES, PRETRAINED


def build_model(model_name=MODEL_NAME, num_classes=NUM_CLASSES, pretrained=PRETRAINED):
    """
    Build a classification backbone for 12-class solar thermal defect detection.

    Supports: resnet18, efficientnet_b0, convnext_tiny.
    """
    name = model_name.lower()

    if name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    if name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model

    if name == "convnext_tiny":
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        model = models.convnext_tiny(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model

    raise ValueError(f"Unsupported model_name: {model_name}")
