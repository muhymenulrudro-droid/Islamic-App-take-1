import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import os


def get_data_loaders(data_dir='data', batch_size=32, target_size=(224, 224)):
    """
    Creates data loaders for training and testing using FER-2013 folders.
    Also returns class counts for computing class-balanced loss.
    """
    transform = transforms.Compose([
        transforms.Resize(target_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    train_dataset = torchvision.datasets.ImageFolder(
        os.path.join(data_dir, 'train'), transform=transform
    )
    test_dataset = torchvision.datasets.ImageFolder(
        os.path.join(data_dir, 'test'), transform=transform
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=batch_size,
                             shuffle=False, num_workers=4)

    class_names = train_dataset.classes

    # Compute class counts for balanced loss
    targets = torch.tensor(train_dataset.targets)
    class_counts = torch.bincount(targets, minlength=len(class_names)).float()

    return train_loader, test_loader, class_names, class_counts


def build_model(model_name='resnet18', num_classes=7, fine_tune=False):
    """
    Builds a transfer-learning model.

    Algorithm 1 (Baseline): ResNet18 with frozen backbone.
    Algorithm 2 (Alternative): MobileNetV2 with frozen backbone.

    Args:
        model_name (str): 'resnet18' or 'mobilenet_v2'.
        num_classes (int): Number of output classes.
        fine_tune (bool): If True, unfreezes last block for partial finetuning.
    """
    if model_name == 'resnet18':
        model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)

        # Freeze backbone
        for param in model.parameters():
            param.requires_grad = False

        # Optionally unfreeze last block for fine-tuning
        if fine_tune:
            for param in model.layer4.parameters():
                param.requires_grad = True

        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes)
        )
        return model

    elif model_name == 'mobilenet_v2':
        model = torchvision.models.mobilenet_v2(weights=torchvision.models.MobileNet_V2_Weights.DEFAULT)

        for param in model.features.parameters():
            param.requires_grad = False

        if fine_tune:
            # Unfreeze last inverted residual block
            for param in model.features[-1].parameters():
                param.requires_grad = True

        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes)
        )
        return model

    else:
        raise ValueError(f"Unsupported model_name: {model_name}")


def compute_class_weights(class_counts, device):
    """
    Converts raw class counts into inverse-frequency weights.
    """
    # Avoid division by zero
    class_counts = class_counts.clone()
    class_counts[class_counts == 0] = 1.0
    weights = 1.0 / class_counts
    weights = weights / weights.mean()
    return weights.to(device)


def train_model(model, train_loader, test_loader, class_counts,
                num_epochs=10, learning_rate=0.001, device='cuda',
                label_smoothing=0.1):
    """
    Trains a model with:
    - Class-balanced cross-entropy loss (to combat FER-2013 imbalance)
    - Label smoothing (regularization)
    """
    model.to(device)

    class_weights = compute_class_weights(class_counts, device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)

    # Only optimize trainable parameters
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                           lr=learning_rate)

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        with tqdm(train_loader, desc=f'Epoch {epoch + 1}/{num_epochs}') as pbar:
            for images, labels in pbar:
                images, labels = images.to(device), labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

                pbar.set_postfix(
                    loss=running_loss / max(1, len(train_loader)),
                    accuracy=100 * correct / max(1, total)
                )

        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        print(f'Validation Accuracy: {100 * val_correct / max(1, val_total):.2f}%')

    print('Training complete.')


def save_model(model, path='emotion_model.pth'):
    """
    Saves the model state dict.
    """
    torch.save(model.state_dict(), path)
    print(f'Model saved to {path}')


if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    train_loader, test_loader, class_names, class_counts = get_data_loaders()
    print(f'Classes: {class_names}')

    # Algorithm 1: Baseline ResNet18 (frozen backbone)
    resnet_model = build_model(model_name='resnet18',
                               num_classes=len(class_names),
                               fine_tune=False)
    print("Training Algorithm 1: ResNet18 baseline")
    train_model(resnet_model, train_loader, test_loader, class_counts,
                device=device)
    save_model(resnet_model, path='emotion_model_resnet18.pth')
    # Keep original name for compatibility with real_time_inference.py
    save_model(resnet_model, path='emotion_model.pth')

    # Algorithm 2: Improved MobileNetV2 with partial fine-tuning
    mobilenet_model = build_model(model_name='mobilenet_v2',
                                  num_classes=len(class_names),
                                  fine_tune=True)
    print("Training Algorithm 2: MobileNetV2 (fine-tuned with balancing + label smoothing)")
    train_model(mobilenet_model, train_loader, test_loader, class_counts,
                device=device)
    save_model(mobilenet_model, path='emotion_model_mobilenet_v2.pth')