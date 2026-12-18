import timm
import torch
from torchgeo.models import ResNet50_Weights, ViTSmall16_Weights, resnet50, vit_small_patch16_224

from config import CHECKPOINTS

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
RGB = [3, 2, 1]


def load(name):
    if name == "resnet50_imagenet":
        return timm.create_model("resnet50", pretrained=True, num_classes=0)
    if name == "resnet50_moco":
        model = resnet50(weights=ResNet50_Weights.SENTINEL2_ALL_MOCO)
    elif name == "resnet50_dino":
        model = resnet50(weights=ResNet50_Weights.SENTINEL2_ALL_DINO)
    elif name == "vits16_dino":
        model = vit_small_patch16_224(weights=ViTSmall16_Weights.SENTINEL2_ALL_DINO)
    elif name == "vits16_moco":
        model = vit_small_patch16_224(weights=ViTSmall16_Weights.SENTINEL2_ALL_MOCO)
    else:
        model = timm.create_model("vit_small_patch16_224", in_chans=13, num_classes=0)
        model.load_state_dict(torch.load(CHECKPOINTS / f"{name}.pt", map_location="cpu"))
        return model
    model.reset_classifier(0)
    return model


def normalize(x, name):
    if name == "resnet50_imagenet":
        rgb = (x[:, RGB] / 3000).clamp(0, 1)
        return (rgb - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)
    return x / 10000
