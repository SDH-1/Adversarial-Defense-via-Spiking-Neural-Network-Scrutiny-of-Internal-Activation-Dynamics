import torch
import torch.nn as nn
from torchvision import models

def get_original_resnet50_cifar10(num_classes=10, pretrained_weights_path=None):
    """
    Build a CIFAR-10 adapted ResNet-50 model.
    Standard ResNet-50 is designed for ImageNet; its initial conv and pooling layers are too aggressive for 32x32 images.
    We adapt it as follows:
    1. Modify the initial conv layer (conv1) kernel_size and stride.
    2. Remove the initial max pooling layer.
    3. Modify the final fully connected layer to match the number of classes.
    """

    model = models.resnet50(weights=None)

    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)

    model.maxpool = nn.Identity()

    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)

    if pretrained_weights_path:
        try:

            model.load_state_dict(torch.load(pretrained_weights_path))
            print(f"Loaded ResNet-50 pretrained weights from {pretrained_weights_path} successfully.")
        except Exception as e:
            print(f"Failed to load ResNet-50 pretrained weights: {e}. Will use randomly initialized weights.")

    return model

if __name__ == '__main__':
    model = get_original_resnet50_cifar10()
    print("CIFAR-10 adapted ResNet-50 model architecture:")

    dummy_input = torch.randn(2, 3, 32, 32)
    try:

        x = model.conv1(dummy_input)
        x = model.bn1(x)
        x = model.relu(x)

        print(f"Input shape: {dummy_input.shape}")

        x = model.layer1(x)
        print(f"Probe position 'layer1' output shape: {x.shape} -> Probe output dims (256, 32, 32)")

        x = model.layer2(x)
        print(f"Probe position 'layer2' output shape: {x.shape} -> Probe output dims (512, 16, 16)")

        x = model.layer3(x)
        print(f"Probe position 'layer3' output shape: {x.shape} -> Probe output dims (1024, 8, 8)")

        x = model.layer4(x)
        print(f"Probe position 'layer4' output shape: {x.shape} -> Probe output dims (2048, 4, 4)")

        x = model.avgpool(x)
        x = torch.flatten(x, 1)
        output = model.fc(x)
        print(f"Final output shape: {output.shape}")

    except Exception as e:
        print(f"Error during model test: {e}")

