import torch
import torch.nn as nn
from torchvision import models
from torchvision.transforms import functional as F_trans

def get_original_vit_b_16_cifar10(num_classes=10, pretrained_weights_path=None):
    """
    Build a CIFAR-10 adapted Vision Transformer (ViT-B/16) model.
    ViT-B/16 is designed for 224x224 ImageNet images. For 32x32 CIFAR-10,
    if used directly, the number of patches is too small ((32/16)^2=4), which would severely affect performance.
    We adopt the standard approach: upsample images to 224x224 before feeding them into the model.
    """

    from torchvision.models.vision_transformer import VisionTransformer

    model = VisionTransformer(
        image_size=224,
        patch_size=8,
        num_layers=12,
        num_heads=12,
        hidden_dim=768,
        mlp_dim=3072,
        num_classes=num_classes
    )

    hidden_dim = model.hidden_dim

    model.heads = nn.Sequential(
        nn.LayerNorm(hidden_dim),
        nn.Dropout(0.3),
        nn.Linear(hidden_dim, num_classes)
    )

    if pretrained_weights_path:
        try:
            model.load_state_dict(torch.load(pretrained_weights_path))
            print(f"Loaded ViT-B/16 pretrained weights from {pretrained_weights_path} successfully.")
        except Exception as e:
            print(f"Failed to load ViT-B/16 pretrained weights: {e}. Will use randomly initialized weights.")

    def forward_hook(self, x):

        if x.shape[2] != 224 or x.shape[3] != 224:
            x = F_trans.resize(x, size=(224, 224))

        x = self._process_input(x)
        n = x.shape[0]
        batch_class_token = self.class_token.expand(n, -1, -1)
        x = torch.cat([batch_class_token, x], dim=1)
        x = self.encoder(x)

        x = x[:, 0]
        x = self.heads(x)
        return x

    import types
    model.forward = types.MethodType(forward_hook, model)

    return model

if __name__ == '__main__':
    model = get_original_vit_b_16_cifar10()
    print("CIFAR-10 adapted Vision Transformer (ViT-B/16) model architecture:")

    dummy_input = torch.randn(2, 3, 32, 32)
    try:
        print(f"Input shape: {dummy_input.shape}")

        x = F_trans.resize(dummy_input, size=(224, 224))
        x = model._process_input(x)
        n = x.shape[0]
        batch_class_token = model.class_token.expand(n, -1, -1)
        x = torch.cat([batch_class_token, x], dim=1)

        x = model.encoder.layers[3](x)
        print(f"Probe position 'encoder.layers.3' output shape: {x.shape} -> Probe output dims ({x.shape[1]}, {x.shape[2]})")

        x = model.encoder.layers[7](x)
        print(f"Probe position 'encoder.layers.7' output shape: {x.shape} -> Probe output dims ({x.shape[1]}, {x.shape[2]})")

        x = model.encoder.layers[11](x)
        print(f"Probe position 'encoder.layers.11' output shape: {x.shape} -> Probe output dims ({x.shape[1]}, {x.shape[2]})")

        x = x[:, 0]
        output = model.heads(x)
        print(f"Final output shape: {output.shape}")

    except Exception as e:
        print(f"Error during model test: {e}")

