import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import numpy as np
import matplotlib.pyplot as plt
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torchvision.transforms import RandAugment

from original_vit_model import get_original_vit_b_16_cifar10

class EMA():
    def __init__(self, model, decay):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}

    def register(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()

    def copy_to(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])

    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.backup
                param.data.copy_(self.backup[name])
        self.backup = {}

    def store(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()

def get_transforms_cifar10_for_vit_training():

    cifar10_mean = (0.4914, 0.4822, 0.4465)
    cifar10_std = (0.2023, 0.1994, 0.2010)

    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(p=0.5),

        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),

        RandAugment(num_ops=2, magnitude=9),
        transforms.ToTensor(),
        transforms.Normalize(cifar10_mean, cifar10_std),

        transforms.RandomErasing(p=0.2, scale=(0.02, 0.2), ratio=(0.3, 3.3)),

    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(cifar10_mean, cifar10_std)
    ])
    return transform_train, transform_test

def train_original_vit(model, train_loader, test_loader, num_epochs, learning_rate, device, save_path, warmup_epochs=15, label_smoothing=0.1, weight_decay=0.05):

    train_losses = []
    train_accs = []
    test_losses = []
    test_accs = []
    model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    try:
        from lion_pytorch import Lion
        optimizer = Lion(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        print("Using Lion optimizer")
    except ImportError:

        optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay, betas=(0.9, 0.999), eps=1e-8)
        print("Using AdamW optimizer")

    warmup_scheduler = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs)

    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs-warmup_epochs, eta_min=learning_rate/20)

    scheduler = SequentialLR(optimizer,
                            schedulers=[warmup_scheduler, cosine_scheduler],
                            milestones=[warmup_epochs])

    ema = EMA(model, decay=0.99)
    ema.register()
    use_ema = True
    print("Using EMA model averaging with decay rate 0.99")

    best_test_acc = 0.0

    accumulation_steps = 1

    scaler = torch.cuda.amp.GradScaler() if device.type == 'cuda' else None

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        progress_bar_train = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Training]")
        for i, (inputs, labels) in enumerate(progress_bar_train):
            inputs, labels = inputs.to(device), labels.to(device)

            if scaler is not None:
                with torch.cuda.amp.autocast():
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)

                    loss = loss / accumulation_steps

                scaler.scale(loss).backward()

                if (i + 1) % accumulation_steps == 0 or (i + 1) == len(train_loader):

                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()

                    if use_ema:
                        ema.update()
            else:

                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss = loss / accumulation_steps
                loss.backward()

                if (i + 1) % accumulation_steps == 0 or (i + 1) == len(train_loader):

                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                    optimizer.step()
                    optimizer.zero_grad()

                    if use_ema:
                        ema.update()

            running_loss += (loss.item() * accumulation_steps) * inputs.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()

            progress_bar_train.set_postfix(loss=loss.item() * accumulation_steps, acc=f"{(100*correct_train/total_train):.2f}%")

        epoch_loss_train = running_loss / total_train
        epoch_acc_train = 100 * correct_train / total_train
        print(f"Epoch {epoch+1} - Train Loss: {epoch_loss_train:.4f}, Train Acc: {epoch_acc_train:.2f}%")

        train_losses.append(epoch_loss_train)
        train_accs.append(epoch_acc_train)

        model.eval()
        correct_test = 0
        total_test = 0
        running_loss_test = 0.0

        if use_ema:
            ema.store()
            ema.copy_to()

        with torch.no_grad():
            progress_bar_test = tqdm(test_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Testing]")
            for inputs, labels in progress_bar_test:
                inputs, labels = inputs.to(device), labels.to(device)

                if scaler is not None:
                    with torch.cuda.amp.autocast():
                        outputs = model(inputs)
                        loss_test = criterion(outputs, labels)
                else:
                    outputs = model(inputs)
                    loss_test = criterion(outputs, labels)

                running_loss_test += loss_test.item() * inputs.size(0)
                _, predicted = torch.max(outputs.data, 1)
                total_test += labels.size(0)
                correct_test += (predicted == labels).sum().item()
                progress_bar_test.set_postfix(acc=f"{(100*correct_test/total_test):.2f}%")

        if use_ema:
            ema.restore()

        epoch_loss_test = running_loss_test / total_test
        epoch_acc_test = 100 * correct_test / total_test
        print(f"Epoch {epoch+1} - Test Loss: {epoch_loss_test:.4f}, Test Acc: {epoch_acc_test:.2f}%")

        test_losses.append(epoch_loss_test)
        test_accs.append(epoch_acc_test)

        if epoch_acc_test > best_test_acc:
            best_test_acc = epoch_acc_test

            if use_ema:
                ema.store()
                ema.copy_to()
                torch.save(model.state_dict(), save_path)
                ema.restore()
            else:
                torch.save(model.state_dict(), save_path)
            print(f"At epoch {epoch+1} achieved new best test accuracy: {best_test_acc:.2f}%. Model saved to: {save_path}")

        scheduler.step()

    print(f"Original ViT model training completed. Best Test Acc: {best_test_acc:.2f}%")
    print(f"Final model weights saved to: {save_path}")

    return {
        'train_losses': train_losses,
        'train_accs': train_accs,
        'test_losses': test_losses,
        'test_accs': test_accs,
        'best_test_acc': best_test_acc
    }

def plot_training_results(history):
    """Plot training and test loss and accuracy curves"""
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 2, 1)
    plt.plot(history['train_losses'], label='Train Loss')
    plt.plot(history['test_losses'], label='Test Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Test Loss')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(history['train_accs'], label='Train Acc')
    plt.plot(history['test_accs'], label='Test Acc')
    plt.axhline(y=80, color='r', linestyle='--', label='Target Accuracy (80%)')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title('Training and Test Accuracy')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('vit_training_results.png')
    plt.show()

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    num_epochs = 50
    batch_size = 64
    learning_rate = 5e-4
    warmup_epochs = 5
    label_smoothing = 0.05
    weight_decay = 0.01

    save_model_path = "../../checkpoints/original_vit_b_16_cifar10_optimized.pth"

    transform_train, transform_test = get_transforms_cifar10_for_vit_training()

    train_dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)

    test_dataset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    original_vit_model = get_original_vit_b_16_cifar10(num_classes=10)

    history = train_original_vit(
        model=original_vit_model,
        train_loader=train_loader,
        test_loader=test_loader,
        num_epochs=num_epochs,
        learning_rate=learning_rate,
        device=device,
        save_path=save_model_path,
        warmup_epochs=warmup_epochs,
        label_smoothing=label_smoothing,
        weight_decay=weight_decay
    )

    plot_training_results(history)

    test_accs = history['test_accs']
    for i, acc in enumerate(test_accs):
        if acc >= 80:
            print(f"At epoch {i+1} reached {acc:.2f}% accuracy, exceeded 80% target")
            break
    else:
        print(f"Within {num_epochs} epochs did not reach 80% accuracy target, best accuracy was {max(test_accs):.2f}%")

if __name__ == '__main__':
    main()

