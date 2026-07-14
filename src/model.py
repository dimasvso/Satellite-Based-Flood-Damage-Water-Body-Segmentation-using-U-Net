import segmentation_models_pytorch as smp
import torch

def build_unet():
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=3,
        classes=1
    )
    return model

if __name__ == "__main__":
    model = build_unet()
    x = torch.randn(4, 3, 256, 256)
    y = model(x)
    print("Input shape:", x.shape)
    print("Output shape:", y.shape)