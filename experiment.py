"""
experiment.py
=============
Trains 4 model variants on FER-2013 and generates comparison plots.

Variants:
  1. ResNet18   Baseline  (frozen backbone, plain CrossEntropy)
  2. ResNet18   Modified  (last block fine-tuned, class-balanced + label smoothing)
  3. MobileNetV2 Baseline (frozen backbone, plain CrossEntropy)
  4. MobileNetV2 Modified (last block fine-tuned, class-balanced + label smoothing)

Outputs (saved to results/):
  - metrics.csv                  — per-epoch metrics for all 4 variants
  - accuracy_comparison.png      — validation accuracy curves
  - loss_comparison.png          — training loss curves
  - final_accuracy_bar.png       — bar chart of final epoch val accuracy

Usage:
  python experiment.py [--epochs N] [--batch_size B] [--data_dir PATH]
"""

import os
import argparse
import csv
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


# ─── Data Loader ──────────────────────────────────────────────────────────────

def get_data_loaders(data_dir='data', batch_size=32, target_size=(224, 224)):
    """Creates train and test DataLoaders from FER-2013 image folders."""
    train_transform = transforms.Compose([
        transforms.Resize(target_size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    test_transform = transforms.Compose([
        transforms.Resize(target_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = torchvision.datasets.ImageFolder(
        os.path.join(data_dir, 'train'), transform=train_transform)
    test_dataset = torchvision.datasets.ImageFolder(
        os.path.join(data_dir, 'test'), transform=test_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                               shuffle=True, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size,
                              shuffle=False, num_workers=0, pin_memory=True)

    targets = torch.tensor(train_dataset.targets)
    class_counts = torch.bincount(targets, minlength=len(train_dataset.classes)).float()
    return train_loader, test_loader, train_dataset.classes, class_counts


# ─── Model Builder ────────────────────────────────────────────────────────────

def build_model(model_name, num_classes, fine_tune):
    """
    Build a transfer-learning model.
    fine_tune=False → fully frozen backbone (baseline)
    fine_tune=True  → last block unfrozen (modified)
    """
    if model_name == 'resnet18':
        model = torchvision.models.resnet18(
            weights=torchvision.models.ResNet18_Weights.DEFAULT)
        for param in model.parameters():
            param.requires_grad = False
        if fine_tune:
            for param in model.layer4.parameters():
                param.requires_grad = True
        in_features = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_features, num_classes))

    elif model_name == 'mobilenet_v2':
        model = torchvision.models.mobilenet_v2(
            weights=torchvision.models.MobileNet_V2_Weights.DEFAULT)
        for param in model.features.parameters():
            param.requires_grad = False
        if fine_tune:
            for param in model.features[-1].parameters():
                param.requires_grad = True
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(in_features, num_classes))
    else:
        raise ValueError(f"Unknown model: {model_name}")

    return model


# ─── Training Loop ────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    return total_loss / len(loader), 100.0 * correct / max(1, total)


def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100.0 * correct / max(1, total)


# ─── Single Experiment Run ────────────────────────────────────────────────────

def run_experiment(model_name, variant_name, fine_tune, use_modifications,
                   train_loader, test_loader, class_counts, num_classes,
                   num_epochs, learning_rate, device):
    """
    Trains one variant and returns per-epoch metrics.
    use_modifications=False → baseline (plain CE, frozen backbone)
    use_modifications=True  → modified (class-balanced + label smoothing + fine-tune)
    """
    print(f"\n{'='*60}")
    print(f"  Variant: {variant_name}")
    print(f"{'='*60}")

    model = build_model(model_name, num_classes, fine_tune=fine_tune)
    model.to(device)

    # Loss function
    if use_modifications:
        # Inverse-frequency class weights
        counts = class_counts.clone()
        counts[counts == 0] = 1.0
        weights = 1.0 / counts
        weights = (weights / weights.mean()).to(device)
        criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
    else:
        criterion = nn.CrossEntropyLoss()

    # Only train unfrozen parameters
    trainable_params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = optim.Adam(trainable_params, lr=learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    history = []
    for epoch in range(num_epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion,
                                                optimizer, device)
        val_acc = evaluate(model, test_loader, device)
        scheduler.step()
        history.append({
            'epoch': epoch + 1,
            'train_loss': round(train_loss, 4),
            'train_acc': round(train_acc, 2),
            'val_acc': round(val_acc, 2),
        })
        print(f"  Epoch {epoch+1:02d}/{num_epochs} | "
              f"Loss: {train_loss:.4f} | "
              f"Train Acc: {train_acc:.2f}% | "
              f"Val Acc: {val_acc:.2f}%")

    # Save model weights
    save_name = f"emotion_model_{variant_name.replace(' ', '_').lower()}.pth"
    torch.save(model.state_dict(), save_name)
    if variant_name == 'ResNet18 Modified':
        torch.save(model.state_dict(), 'emotion_model.pth')
    print(f"  Saved model weights to {save_name}")

    return history


# ─── Plotting ─────────────────────────────────────────────────────────────────

COLORS = {
    'ResNet18 Baseline':    '#2196F3',
    'ResNet18 Modified':    '#0D47A1',
    'MobileNetV2 Baseline': '#FF9800',
    'MobileNetV2 Modified': '#E65100',
}
MARKERS = {
    'ResNet18 Baseline':    'o',
    'ResNet18 Modified':    's',
    'MobileNetV2 Baseline': '^',
    'MobileNetV2 Modified': 'D',
}


def plot_metric(all_results, metric_key, ylabel, title, filename):
    fig, ax = plt.subplots(figsize=(10, 6))
    for variant_name, history in all_results.items():
        epochs = [h['epoch'] for h in history]
        values = [h[metric_key] for h in history]
        ax.plot(epochs, values,
                label=variant_name,
                color=COLORS[variant_name],
                marker=MARKERS[variant_name],
                linewidth=2, markersize=7)

    ax.set_xlabel('Epoch', fontsize=13)
    ax.set_ylabel(ylabel, fontsize=13)
    ax.set_title(title, fontsize=15, fontweight='bold')
    ax.legend(fontsize=11, loc='best')
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"  Saved plot: {filename}")


def plot_final_bar(all_results, filename):
    names = list(all_results.keys())
    final_accs = [all_results[n][-1]['val_acc'] for n in names]
    colors = [COLORS[n] for n in names]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(names, final_accs, color=colors, width=0.5, edgecolor='black')
    for bar, acc in zip(bars, final_accs):
        ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.3,
                f'{acc:.1f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')

    ax.set_ylim(0, max(final_accs) + 10)
    ax.set_ylabel('Final Validation Accuracy (%)', fontsize=13)
    ax.set_title('Final Validation Accuracy — Baseline vs. Modified', fontsize=15, fontweight='bold')
    ax.set_xticklabels(names, rotation=15, ha='right', fontsize=11)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"  Saved plot: {filename}")


# ─── Save CSV ─────────────────────────────────────────────────────────────────

def save_csv(all_results, filepath):
    rows = []
    for variant_name, history in all_results.items():
        for h in history:
            rows.append({
                'variant': variant_name,
                'epoch': h['epoch'],
                'train_loss': h['train_loss'],
                'train_acc': h['train_acc'],
                'val_acc': h['val_acc'],
            })
    with open(filepath, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['variant', 'epoch', 'train_loss', 'train_acc', 'val_acc'])
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Saved metrics: {filepath}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Run FER-2013 experiments')
    parser.add_argument('--epochs', type=int, default=10,
                        help='Number of training epochs (default: 10)')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--data_dir', type=str, default='data')
    args = parser.parse_args()

    os.makedirs('results', exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")

    print("\nLoading data...")
    train_loader, test_loader, class_names, class_counts = get_data_loaders(
        data_dir=args.data_dir, batch_size=args.batch_size)
    num_classes = len(class_names)
    print(f"Classes: {class_names}")
    print(f"Class counts: {dict(zip(class_names, class_counts.int().tolist()))}")

    # ── Define 4 Variants ──────────────────────────────────────────────────────
    variants = [
        dict(model_name='resnet18',     variant_name='ResNet18 Baseline',
             fine_tune=False, use_modifications=False),
        dict(model_name='resnet18',     variant_name='ResNet18 Modified',
             fine_tune=True,  use_modifications=True),
        dict(model_name='mobilenet_v2', variant_name='MobileNetV2 Baseline',
             fine_tune=False, use_modifications=False),
        dict(model_name='mobilenet_v2', variant_name='MobileNetV2 Modified',
             fine_tune=True,  use_modifications=True),
    ]

    all_results = {}
    for v in variants:
        history = run_experiment(
            model_name=v['model_name'],
            variant_name=v['variant_name'],
            fine_tune=v['fine_tune'],
            use_modifications=v['use_modifications'],
            train_loader=train_loader,
            test_loader=test_loader,
            class_counts=class_counts,
            num_classes=num_classes,
            num_epochs=args.epochs,
            learning_rate=args.lr,
            device=device,
        )
        all_results[v['variant_name']] = history

    # ── Save CSV ───────────────────────────────────────────────────────────────
    print("\nSaving results...")
    save_csv(all_results, 'results/metrics.csv')

    # ── Generate Plots ─────────────────────────────────────────────────────────
    plot_metric(all_results,
                metric_key='val_acc',
                ylabel='Validation Accuracy (%)',
                title='Validation Accuracy per Epoch — Baseline vs. Modified',
                filename='results/accuracy_comparison.png')

    plot_metric(all_results,
                metric_key='train_loss',
                ylabel='Training Loss',
                title='Training Loss per Epoch — Baseline vs. Modified',
                filename='results/loss_comparison.png')

    plot_final_bar(all_results, filename='results/final_accuracy_bar.png')

    # ── Print Summary Table ────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  EXPERIMENT SUMMARY")
    print("="*60)
    print(f"  {'Variant':<25} {'Final Val Acc':>15}")
    print(f"  {'-'*25} {'-'*15}")
    for variant_name, history in all_results.items():
        final_acc = history[-1]['val_acc']
        print(f"  {variant_name:<25} {final_acc:>14.2f}%")
    print("="*60)
    print("\nAll results saved to results/")


if __name__ == '__main__':
    main()
