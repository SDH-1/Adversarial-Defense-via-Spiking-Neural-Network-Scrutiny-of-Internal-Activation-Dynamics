import torch
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader, Subset

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_TRAIN_STD = (0.2470, 0.2435, 0.2616)
CIFAR10_EVAL_STD = (0.2470, 0.2435, 0.2616)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

def get_cifar10_train_transform():
    return transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_TRAIN_STD)
    ])

def get_cifar10_eval_transform():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_EVAL_STD)
    ])

def get_imagenet_train_transform():
    return transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ])

def get_imagenet_eval_transform():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ])

def get_cifar10_loaders(data_dir='./data', batch_size=32, train_samples=30000, eval_samples=1000,
                        num_workers=2):
    train_transform = get_cifar10_train_transform()
    eval_transform = get_cifar10_eval_transform()

    train_full = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=train_transform)
    test_full = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=eval_transform)

    train_subset = Subset(train_full, list(range(min(train_samples, len(train_full)))))
    eval_subset = Subset(test_full, list(range(min(eval_samples, len(test_full)))))

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    eval_loader = DataLoader(eval_subset, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_full, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)

    return train_loader, eval_loader, test_loader

def get_imagenet_loaders(data_dir='./data/imagenet', batch_size=32, num_workers=4):
    train_transform = get_imagenet_train_transform()
    eval_transform = get_imagenet_eval_transform()

    train_dataset = datasets.ImageFolder(root=f'{data_dir}/train', transform=train_transform)
    val_dataset = datasets.ImageFolder(root=f'{data_dir}/val', transform=eval_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader

