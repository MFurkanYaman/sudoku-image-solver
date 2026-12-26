"""
Model eğitimi modülü.

Kullanım (ana klasörden):
    python train.py
"""

import os

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.model import DigitCNN

DATA_PATH = "data/digits/digits.npz"
MODEL_PATH = "models/digit_cnn.pt"
TEST_RATIO = 0.2   # Sınav için ayrılacak yazı tipi oranı
SEED = 0
BATCH_SIZE = 64    # Modele bir seferde gösterilen resim sayısı
LEARNING_RATE = 0.001
EPOCHS = 10         # Verinin üzerinden kaç kez geçileceği


def load_data():
    """Veri setini yükler ve yazı tipine göre eğitim / sınav olarak ikiye ayırır."""
    data = np.load(DATA_PATH)
    images, labels, font_ids = data["images"], data["labels"], data["font_ids"]

    # Sınav için rastgele yazı tipleri seç
    fonts = np.unique(font_ids)
    rng = np.random.default_rng(SEED)
    test_fonts = rng.choice(fonts, round(len(fonts) * TEST_RATIO), replace=False)

    is_test = np.isin(font_ids, test_fonts)
    train = images[~is_test], labels[~is_test]
    test = images[is_test], labels[is_test]
    return train, test


def make_loader(images, labels, shuffle):
    """Resimleri ve cevapları modelin istediği biçime çevirip gruplara böler."""
    x = torch.tensor(images, dtype=torch.float32).unsqueeze(1) / 255   # 0-255 -> 0-1
    y = torch.tensor(labels, dtype=torch.long) - 1                     # 1-9 -> 0-8
    return DataLoader(TensorDataset(x, y), batch_size=BATCH_SIZE, shuffle=shuffle)


def train_one_epoch(model, loader, optimizer, loss_fn):
    """Eğitim verisinin üzerinden bir kez geçer, ortalama hatayı döndürür."""
    model.train()
    total = 0
    for x, y in loader:
        optimizer.zero_grad()       # Önceki grubun düzeltmelerini temizle
        scores = model(x)           # 1. Tahmin et
        loss = loss_fn(scores, y)   # 2. Ne kadar yanıldın?
        loss.backward()             # 3. Hangi sayı ne kadar suçlu?
        optimizer.step()            # 4. Sayıları biraz düzelt
        total += loss.item() * len(x)
    return total / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader):
    """Modeli sınava sokar; doğruluk oranını ve yanlışların (doğru, tahmin) listesini döndürür."""
    model.eval()
    mistakes = []
    for x, y in loader:
        guess = model(x).argmax(dim=1)   # En yüksek puanlı rakam
        for true, pred in zip(y, guess):
            if true != pred:
                mistakes.append((int(true) + 1, int(pred) + 1))   # 0-8 -> 1-9
    total = len(loader.dataset)
    return (total - len(mistakes)) / total, mistakes


def fit(images, labels, test_loader=None):
    """Sıfırdan bir model eğitir; test_loader verilirse her turdan sonra sınav yapar."""
    torch.manual_seed(SEED)
    loader = make_loader(images, labels, shuffle=True)
    model = DigitCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(1, EPOCHS + 1):
        line = f"  Tur {epoch}: hata = {train_one_epoch(model, loader, optimizer, loss_fn):.3f}"
        if test_loader is not None:
            accuracy, mistakes = evaluate(model, test_loader)
            line += f", doğruluk = %{accuracy * 100:.1f}, yanlış = {len(mistakes)}"
        print(line)
    return model


def main():
    train, test = load_data()

    print("1) Sınav: bazı yazı tipleri saklanarak eğitim")
    fit(*train, test_loader=make_loader(*test, shuffle=False))

    print("2) Son model: bütün yazı tipleriyle eğitim")
    images = np.concatenate([train[0], test[0]])
    labels = np.concatenate([train[1], test[1]])
    model = fit(images, labels)

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Model kaydedildi -> {MODEL_PATH}")


if __name__ == "__main__":
    main()