import timm
import torch.nn as nn


def build_model(name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    return timm.create_model(name, pretrained=pretrained, num_classes=num_classes)
