import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from tqdm import tqdm
import os

from original_res_model import get_original_resnet50_cifar10

def get_transforms_cifar10_for_resnet_training():

    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    return transform_train, transform_test

def train_original_resnet(model, train_loader, test_loader, num_epochs, learning_rate, device, save_path):
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=5e-4)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    best_test_acc = 0.0

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        progress_bar_train = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Training]")
        for i, (inputs, labels) in enumerate(progress_bar_train):
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()

            progress_bar_train.set_postfix(loss=loss.item(), acc=f"{(100*correct_train/total_train):.2f}%")

        epoch_loss_train = running_loss / total_train
        epoch_acc_train = 100 * correct_train / total_train
        print(f"Epoch {epoch+1} - Train Loss: {epoch_loss_train:.4f}, Train Acc: {epoch_acc_train:.2f}%")

        model.eval()
        correct_test = 0
        total_test = 0
        running_loss_test = 0.0
        with torch.no_grad():
            progress_bar_test = tqdm(test_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Testing]")
            for inputs, labels in progress_bar_test:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss_test = criterion(outputs, labels)
                running_loss_test += loss_test.item() * inputs.size(0)
                _, predicted = torch.max(outputs.data, 1)
                total_test += labels.size(0)
                correct_test += (predicted == labels).sum().item()
                progress_bar_test.set_postfix(acc=f"{(100*correct_test/total_test):.2f}%")

        epoch_loss_test = running_loss_test / total_test
        epoch_acc_test = 100 * correct_test / total_test
        print(f"Epoch {epoch+1} - Test Loss: {epoch_loss_test:.4f}, Test Acc: {epoch_acc_test:.2f}%")

        if epoch_acc_test > best_test_acc:
            best_test_acc = epoch_acc_test
            torch.save(model.state_dict(), save_path)
            print(f"At epoch {epoch+1} achieved new best test accuracy: {best_test_acc:.2f}%. Model saved to: {save_path}")

        scheduler.step()

    print(f"Original ResNet model training completed. Best Test Acc: {best_test_acc:.2f}%")
    print(f"Final model weights saved to: {save_path}")

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    num_epochs = 30
    batch_size = 128
    learning_rate = 0.05

    save_model_path = "../../checkpoints/original_resnet50_cifar10_pretrained.pth"

    transform_train, transform_test = get_transforms_cifar10_for_resnet_training()

    train_dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)

    test_dataset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    original_resnet_model = get_original_resnet50_cifar10(num_classes=10)

    train_original_resnet(original_resnet_model, train_loader, test_loader, num_epochs, learning_rate, device, save_model_path)

if __name__ == '__main__':
    main()

