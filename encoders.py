import timm
import torch
from torchgeo.models import (
    RCF, ResNet18_Weights, ResNet50_Weights, ViTSmall16_Weights, resnet18, resnet50, vit_small_patch16_224,
)

from config import CHECKPOINTS, SEED

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
S2_MEAN = torch.tensor([1612.9, 1397.6, 1322.3, 1373.1, 1561.0, 2108.4, 2390.7, 2318.7, 2581.0, 837.7, 22.0, 2195.2, 1537.4])
S2_STD = torch.tensor([791.0, 854.3, 878.7, 1144.9, 1127.5, 1164.2, 1276.0, 1249.5, 1345.9, 577.5, 47.5, 1340.0, 1142.9])
RGB = [3, 2, 1]

TORCHGEO = {
    "resnet18_moco": (resnet18, ResNet18_Weights.SENTINEL2_ALL_MOCO),
    "resnet18_rgb_moco": (resnet18, ResNet18_Weights.SENTINEL2_RGB_MOCO),
    "resnet50_moco": (resnet50, ResNet50_Weights.SENTINEL2_ALL_MOCO),
    "resnet50_dino": (resnet50, ResNet50_Weights.SENTINEL2_ALL_DINO),
    "vits16_dino": (vit_small_patch16_224, ViTSmall16_Weights.SENTINEL2_ALL_DINO),
    "vits16_moco": (vit_small_patch16_224, ViTSmall16_Weights.SENTINEL2_ALL_MOCO),
}


class RandomFeatures(RCF):
    def __init__(self, features=4096):
        super().__init__(len(S2_MEAN), features, kernel_size=3, bias=-1.0, seed=SEED + 1)
        self.num_features = features

    def forward(self, x):
        return torch.cat([super(RandomFeatures, self).forward(chunk) for chunk in x.split(16)])


class BandStatistics(torch.nn.Module):
    num_features = 2 * len(S2_MEAN)

    def forward(self, x):
        return torch.cat([x.mean((-2, -1)), x.std((-2, -1))], dim=1)


def load(name):
    if name.endswith("_imagenet"):
        return timm.create_model(name.removesuffix("_imagenet"), pretrained=True, num_classes=0)
    if name == "rcf":
        return RandomFeatures()
    if name == "bands":
        return BandStatistics()
    if name in TORCHGEO:
        build, weights = TORCHGEO[name]
        model = build(weights=weights)
        model.reset_classifier(0)
        return model
    model = timm.create_model("vit_small_patch16_224", in_chans=13, num_classes=0)
    model.load_state_dict(torch.load(CHECKPOINTS / f"{name}.pt", map_location="cpu"))
    return model


def normalize(x, name):
    if name.endswith("_imagenet"):
        rgb = (x[:, RGB] / 3000).clamp(0, 1)
        return (rgb - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)
    if name == "rcf":
        return (x - S2_MEAN.view(1, -1, 1, 1).to(x.device)) / S2_STD.view(1, -1, 1, 1).to(x.device)
    if "_rgb_" in name:
        return x[:, RGB] / 10000
    return x / 10000
