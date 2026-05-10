import torch
import torch.nn as nn
from torchvision import models

def get_original_vgg16_cifar10(num_classes=10, pretrained_weights_path=None):
    model = models.vgg16_bn(weights=None)
    model.avgpool = nn.AdaptiveAvgPool2d((1, 1))
    model.classifier = nn.Sequential(
        nn.Linear(512 * 1 * 1, 4096),
        nn.ReLU(True),
        nn.Dropout(),
        nn.Linear(4096, 4096),
        nn.ReLU(True),
        nn.Dropout(),
        nn.Linear(4096, num_classes),
    )

    if pretrained_weights_path:
        try:
            model.load_state_dict(torch.load(pretrained_weights_path))
            print(f"Loaded pretrained weights from {pretrained_weights_path} successfully.")
        except Exception as e:
            print(f"Failed to load pretrained weights: {e}. Will use randomly initialized weights.")

    return model

if __name__ == '__main__':
    model = get_original_vgg16_cifar10()
    print("Original VGG16 model architecture (CIFAR-10):")
    dummy_input = torch.randn(2, 3, 32, 32)
    try:
        output = model(dummy_input)
        print(f"ModelInput shape: {dummy_input.shape}")
        print(f"ModelOutput shape: {output.shape}")
    except Exception as e:
        print(f"Error during model test: {e}")

    print("\nVGG16 feature extraction layers:")
    for i, layer in enumerate(model.features):
        print(f"Index {i}: {layer}")

