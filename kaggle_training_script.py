import os
import zipfile
import shutil
import csv
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ==============================================================================
# 1. ROBUST DATA PATH DETECTION (Works on Kaggle, Colab, or Local)
# ==============================================================================
def find_data_dir():
    # Priority: Kaggle input -> local data folder -> current directory
    possible_roots = ['/kaggle/input', 'data', '.', '/kaggle/working']
    for root in possible_roots:
        if not os.path.exists(root): continue
        for dirpath, dirnames, filenames in os.walk(root):
            if 'train' in dirnames and 'test' in dirnames:
                # Double-check it's the FER-2013 structure (must have 'angry' folder)
                if os.path.exists(os.path.join(dirpath, 'train', 'angry')):
                    return dirpath
    return None

DATA_DIR = find_data_dir()
if DATA_DIR:
    print(f"✅ Found dataset at: {DATA_DIR}")
else:
    print("❌ CRITICAL ERROR: Could not find 'train' and 'test' folders.")
    print("Please ensure you've clicked '+ Add Input' on Kaggle and search for 'msambare/fer2013'.")
    if os.path.exists('/kaggle/input'):
        print("Available in /kaggle/input:", os.listdir('/kaggle/input'))
    else:
        print("No /kaggle/input found. Ensure accelerator is enabled.")
    DATA_DIR = 'data' # This will fail later, but at least we've printed errors now.

os.makedirs('results', exist_ok=True)


# ==============================================================================
# 2. DATA LOADER SETUP
# ==============================================================================
def get_data_loaders(data_dir, batch_size=64, target_size=(224, 224)):
    train_transform = transforms.Compose([
        transforms.Resize(target_size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    test_transform = transforms.Compose([
        transforms.Resize(target_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = torchvision.datasets.ImageFolder(os.path.join(data_dir, 'train'), transform=train_transform)
    test_dataset = torchvision.datasets.ImageFolder(os.path.join(data_dir, 'test'), transform=test_transform)

    # Set num_workers=0 to solve the "multiprocessing iteration" error on Kaggle
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    targets = torch.tensor(train_dataset.targets)
    class_counts = torch.bincount(targets, minlength=len(train_dataset.classes)).float()
    return train_loader, test_loader, train_dataset.classes, class_counts


# ==============================================================================
# 3. MODEL ARCHITECTURE
# ==============================================================================
def build_model(model_name, num_classes, fine_tune):
    if model_name == 'resnet18':
        model = torchvision.models.resnet18(weights='DEFAULT')
        for param in model.parameters(): param.requires_grad = False
        if fine_tune:
            for param in model.layer4.parameters(): param.requires_grad = True
        in_features = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_features, num_classes))
    elif model_name == 'mobilenet_v2':
        model = torchvision.models.mobilenet_v2(weights='DEFAULT')
        for param in model.features.parameters(): param.requires_grad = False
        if fine_tune:
            for param in model.features[-1].parameters(): param.requires_grad = True
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_features, num_classes))
    return model


# ==============================================================================
# 4. TRAINING LOGIC
# ==============================================================================
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in tqdm(loader, desc="Training", leave=False):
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
        for images, labels in tqdm(loader, desc="Evaluation", leave=False):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100.0 * correct / max(1, total)

def run_experiment(model_name, variant_name, fine_tune, use_modifications,
                    train_loader, test_loader, class_counts, num_classes,
                    num_epochs, learning_rate, device):
    print(f"\n🚀 Running Variant: {variant_name}")
    model = build_model(model_name, num_classes, fine_tune=fine_tune)
    model.to(device)
    if use_modifications:
        counts = class_counts.clone()
        counts[counts == 0] = 1.0
        weights = 1.0 / counts
        weights = (weights / weights.mean()).to(device)
        criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
    else:
        criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    history = []
    for epoch in range(num_epochs):
        loss, acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_acc = evaluate(model, test_loader, device)
        scheduler.step()
        history.append({'epoch': epoch+1, 'train_loss': round(loss,4), 'train_acc': round(acc,2), 'val_acc': round(val_acc,2)})
        print(f"   Epoch {epoch+1}/{num_epochs} | Loss: {loss:.4f} | Train Acc: {acc:.2f}% | Val Acc: {val_acc:.2f}%")
    
    save_name = f"emotion_model_{variant_name.replace(' ', '_').lower()}.pth"
    torch.save(model.state_dict(), save_name)
    if variant_name == 'ResNet18 Modified':
        torch.save(model.state_dict(), 'emotion_model.pth')
    return history


# ==============================================================================
# 5. MAIN EXECUTION
# ==============================================================================
def plot_metric(all_results, metric_key, ylabel, title, filename):
    plt.figure(figsize=(10, 6))
    for variant, history in all_results.items():
        epochs = [h['epoch'] for h in history]
        values = [h[metric_key] for h in history]
        plt.plot(epochs, values, label=variant, marker='o')
    plt.xlabel('Epoch')
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.savefig(filename, dpi=150)
    plt.show()

if DATA_DIR:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"💻 Device: {device}")
    
    train_loader, test_loader, class_names, class_counts = get_data_loaders(DATA_DIR, batch_size=128)

    variants = [
        dict(model_name='resnet18', variant_name='ResNet18 Baseline', fine_tune=False, use_modifications=False),
        dict(model_name='resnet18', variant_name='ResNet18 Modified', fine_tune=True, use_modifications=True),
        dict(model_name='mobilenet_v2', variant_name='MobileNetV2 Baseline', fine_tune=False, use_modifications=False),
        dict(model_name='mobilenet_v2', variant_name='MobileNetV2 Modified', fine_tune=True, use_modifications=True),
    ]

    all_results = {}
    for v in variants:
        history = run_experiment(**v, train_loader=train_loader, test_loader=test_loader, 
                                 class_counts=class_counts, num_classes=len(class_names), 
                                 num_epochs=10, learning_rate=0.001, device=device)
        all_results[v['variant_name']] = history

    plot_metric(all_results, 'val_acc', 'Val Acc (%)', 'Accuracy Comparison', 'results/accuracy_comparison.png')
    plot_metric(all_results, 'train_loss', 'Train Loss', 'Loss Comparison', 'results/loss_comparison.png')


    # ==============================================================================
    # 6. ZIP ALL RESULTS
    # ==============================================================================
    print("\n📦 Zipping all results...")
    with zipfile.ZipFile('all_results.zip', 'w', zipfile.ZIP_DEFLATED) as zipf:
        if os.path.exists('results'):
            for root, dirs, files in os.walk('results'):
                for f in files:
                    zipf.write(os.path.join(root, f), os.path.relpath(os.path.join(root, f), '.'))
        for f in os.listdir('.'):
            if f.endswith('.pth'):
                zipf.write(f)
    print("✅ Created all_results.zip. Go to the 'Output' section on the right sidebar to download it.")
else:
    print("❌ Aborted: Could not find dataset folder.")
