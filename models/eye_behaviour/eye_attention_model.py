# MobileNetV2 eye attention classifier (attentive vs inattentive)

import torch
import torch.nn as nn
import torchvision.models as models


class EyeAttentionModel(nn.Module):
    def __init__(
        self,
        pretrained: bool = True,
        dropout1: float = 0.3,
        dropout2: float = 0.2,
    ):
        super().__init__()

        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        backbone = models.mobilenet_v2(weights=weights)

        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout1),
            nn.Linear(1280, 256),
            nn.ReLU(),
            nn.Dropout(dropout2),
            nn.Linear(256, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)

    def predict_score(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.forward(x)
        probs = torch.softmax(logits, dim=1)
        return probs[:, 1]

    def freeze_backbone(self):
        for param in self.features.parameters():
            param.requires_grad = False

    def unfreeze_last_blocks(self, n: int = 4):
        total_blocks = len(self.features)
        for i in range(max(0, total_blocks - n), total_blocks):
            for param in self.features[i].parameters():
                param.requires_grad = True
