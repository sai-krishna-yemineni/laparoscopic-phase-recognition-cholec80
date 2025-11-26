import torch
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.nn import CrossEntropyLoss
from torchvision import transforms
from tqdm import tqdm

from datasets.cholec80_dataset import Cholec80Frames
from models.resnet_baseline import ResNetBaseline


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in tqdm(loader, desc="Train"):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_classes = 7  # adjust based on your labels
    model = ResNetBaseline(num_classes=num_classes).to(device)

    # TODO: update with your real CSV path
    train_csv = "data/splits/train.csv"

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    train_dataset = Cholec80Frames(train_csv, transform=transform)
    train_loader = DataLoader(
        train_dataset, batch_size=32, shuffle=True, num_workers=4)

    criterion = CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=1e-4)

    for epoch in range(5):
        loss, acc = train_epoch(model, train_loader,
                                criterion, optimizer, device)
        print(f"Epoch {epoch}: loss={loss:.4f}, acc={acc:.4f}")

    # Save model
    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/resnet_baseline.pth")


if __name__ == "__main__":
    import os
    main()
