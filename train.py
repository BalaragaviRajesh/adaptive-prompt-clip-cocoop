# train.py
import os
import random
import argparse
import json
from datetime import datetime

import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models

from sklearn.metrics import classification_report, confusion_matrix

# -------------------------
# Utilities
# -------------------------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def save_checkpoint(path, model, class_names, optimizer=None, epoch=None, extra=None):
    ckpt = {
        "state_dict": model.state_dict(),
        "classes": class_names,
        "saved_at": datetime.utcnow().isoformat()
    }
    if optimizer is not None:
        ckpt["optimizer_state"] = optimizer.state_dict()
    if epoch is not None:
        ckpt["epoch"] = epoch
    if extra:
        ckpt.update(extra)
    torch.save(ckpt, path)
    print("Saved checkpoint:", path)

def plot_history(history, out_dir):
    plt.figure(figsize=(8,4))
    plt.plot(history['train_loss'], label='train_loss')
    plt.plot(history['val_loss'], label='val_loss')
    plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'loss_curve.png'))
    plt.close()

    plt.figure(figsize=(8,4))
    plt.plot(history['train_acc'], label='train_acc')
    plt.plot(history['val_acc'], label='val_acc')
    plt.xlabel('Epoch'); plt.ylabel('Accuracy'); plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'acc_curve.png'))
    plt.close()

# -------------------------
# Training / Validation
# -------------------------
def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for images, labels in dataloader:
        images = images.to(device); labels = labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc

@torch.no_grad()
def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    for images, labels in dataloader:
        images = images.to(device); labels = labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc

@torch.no_grad()
def evaluate_final(model, dataloader, device, class_names, out_dir):
    model.eval()
    y_true = []
    y_pred = []
    for images, labels in dataloader:
        images = images.to(device)
        outputs = model(images)
        preds = outputs.argmax(dim=1).cpu().numpy()
        y_pred.extend(list(preds))
        y_true.extend(list(labels.numpy()))
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    cm = confusion_matrix(y_true, y_pred)
    with open(os.path.join(out_dir, 'classification_report.txt'), 'w') as f:
        f.write(report)
    np.save(os.path.join(out_dir, 'confusion_matrix.npy'), cm)
    print("Saved classification report and confusion matrix.")
    return y_true, y_pred, report, cm

# -------------------------
# Main
# -------------------------
def get_data_loaders(data_dir, img_size=224, batch_size=32, workers=4):
    # expects subfolders: data_dir/train/<class> , data_dir/val/<class>, data_dir/test/<class>
    train_dir = os.path.join(data_dir, 'train')
    val_dir   = os.path.join(data_dir, 'val')
    test_dir  = os.path.join(data_dir, 'test')

    train_tfms = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.7,1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.1,0.1,0.1,0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    val_tfms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

    train_ds = datasets.ImageFolder(train_dir, transform=train_tfms)
    val_ds   = datasets.ImageFolder(val_dir, transform=val_tfms)
    test_ds  = datasets.ImageFolder(test_dir, transform=val_tfms)

    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=workers)
    val_loader   = torch.utils.data.DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=workers)
    test_loader  = torch.utils.data.DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=workers)

    class_names = train_ds.classes
    return train_loader, val_loader, test_loader, class_names

def build_model(num_classes, pretrained=True):
    model = models.resnet18(pretrained=pretrained)
    # Replace final layer
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

def main(args):
    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    train_loader, val_loader, test_loader, class_names = get_data_loaders(args.data, img_size=args.img_size,
                                                                          batch_size=args.batch_size, workers=args.workers)
    model = build_model(len(class_names), pretrained=True)
    model = model.to(device)

    # Freeze backbone optionally
    if args.freeze_backbone:
        for name, param in model.named_parameters():
            if "fc" not in name:
                param.requires_grad = False
        print("Backbone frozen; only training final FC layer.")

    criterion = nn.CrossEntropyLoss()
    # parameter groups: smaller lr for backbone, larger for fc if fine-tuning
    if args.lr_fc:
        params = [
            {"params": [p for n,p in model.named_parameters() if "fc" not in n], "lr": args.lr},
            {"params": model.fc.parameters(), "lr": args.lr_fc}
        ]
        optimizer = optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    else:
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)

    best_val_acc = 0.0
    history = {"train_loss":[], "train_acc":[], "val_loss":[], "val_acc":[]}
    patience = args.patience
    epochs_no_improve = 0

    for epoch in range(1, args.epochs+1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        scheduler.step()

        print(f"Epoch {epoch}/{args.epochs} - train_loss: {train_loss:.4f}, train_acc: {train_acc:.4f} - val_loss: {val_loss:.4f}, val_acc: {val_acc:.4f}")
        history['train_loss'].append(train_loss); history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss); history['val_acc'].append(val_acc)

        # checkpoint best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            epochs_no_improve = 0
            best_path = os.path.join(args.out_dir, "best_model.pth")
            save_checkpoint(best_path, model, class_names, optimizer=optimizer, epoch=epoch, extra={"val_acc":val_acc})
            print("New best model saved.")
        else:
            epochs_no_improve += 1

        # early stopping
        if epochs_no_improve >= patience:
            print("Early stopping triggered.")
            break

    # save last model
    save_checkpoint(os.path.join(args.out_dir, "last_model.pth"), model, class_names, optimizer=optimizer, epoch=epoch)

    # plotting
    plot_history(history, args.out_dir)
    # final evaluation
    print("Running final evaluation on test set...")
    y_true, y_pred, report, cm = evaluate_final(model, test_loader, device, class_names, args.out_dir)
    with open(os.path.join(args.out_dir, "train_args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    print(report)
    print("Training complete. Best val acc:", best_val_acc)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="Path to dataset root (must contain train/val/test subfolders)")
    parser.add_argument("--out_dir", type=str, default="outputs", help="Where to save checkpoints and plots")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr_fc", type=float, default=None, help="If set, use separate LR for final fc")
    parser.add_argument("--step_size", type=int, default=7)
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--freeze_backbone", action="store_true")
    args = parser.parse_args()
    main(args)
