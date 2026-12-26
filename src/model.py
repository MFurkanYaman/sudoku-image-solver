"""
Rakam tanıma modeli.
"""

import torch
from torch import nn

NUM_CLASSES = 9   # 1-9 (sudokuda 0 yok)


class DigitCNN(nn.Module):
    """28x28 rakam görüntüsüne bakıp 9 rakam için birer puan üretir."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),   # 28x28, 16 filtre
            nn.ReLU(),
            nn.MaxPool2d(2),                              # 14x14
            nn.Conv2d(16, 32, kernel_size=3, padding=1),  # 14x14, 32 filtre
            nn.ReLU(),
            nn.MaxPool2d(2),                              # 7x7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),                                 # 32 * 7 * 7 = 1568 sayı
            nn.Dropout(0.3),
            nn.Linear(32 * 7 * 7, NUM_CLASSES),           # 9 puan
        )

    def forward(self, x):
        return self.classifier(self.features(x))


if __name__ == "__main__":
    model = DigitCNN()
    sample = torch.zeros(1, 1, 28, 28)   # 1 resim, 1 kanal, 28x28
    print("Çıktı:", model(sample).shape)
    print("Öğrenilecek sayı:", sum(p.numel() for p in model.parameters()))