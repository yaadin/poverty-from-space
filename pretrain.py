import argparse
import math

import kornia.augmentation as K
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from config import CHECKPOINTS, POINTS, SEED, TILES

SOURCE = CHECKPOINTS / "ssl4eo_vits16_dino_full.pth"
LOCAL_CROPS = 8
STUDENT_TEMP = 0.1
TEACHER_TEMP = 0.04
CENTER_MOMENTUM = 0.9


class Seasons(Dataset):
    def __init__(self, ids):
        self.ids = ids

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        tile = np.load(TILES / f"{self.ids[i]}.npy", mmap_mode="r")
        seasons = np.random.randint(len(tile), size=3)
        return torch.from_numpy(tile[seasons].astype(np.float32) / 10000)


class Head(nn.Module):
    def __init__(self, dim=384, hidden=2048, bottleneck=256, out=65536):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, bottleneck),
        )
        self.last_layer = nn.utils.weight_norm(nn.Linear(bottleneck, out, bias=False))
        self.last_layer.weight_g.requires_grad = False

    def forward(self, x):
        return self.last_layer(F.normalize(self.mlp(x), dim=-1))


class Dino(nn.Module):
    def __init__(self, drop_path):
        super().__init__()
        self.backbone = timm.create_model(
            "vit_small_patch16_224", in_chans=13, num_classes=0,
            dynamic_img_size=True, drop_path_rate=drop_path,
        )
        self.head = Head()

    def forward(self, crops):
        return self.head(torch.cat([self.backbone(c) for c in crops]))


class BrightnessContrast(nn.Module):
    def forward(self, x):
        n = len(x)
        apply = (torch.rand(n, 1, 1, 1, device=x.device) < 0.8).float()
        brightness = 1 + apply * (torch.rand(n, 1, 1, 1, device=x.device) * 0.8 - 0.4)
        contrast = 1 + apply * (torch.rand(n, 1, 1, 1, device=x.device) * 0.8 - 0.4)
        x = x * brightness
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        return (x - mean) * contrast + mean


class Gray(nn.Module):
    def forward(self, x):
        apply = torch.rand(len(x), 1, 1, 1, device=x.device) < 0.2
        return torch.where(apply, x.mean(1, keepdim=True).expand_as(x), x)


class Solarize(nn.Module):
    def forward(self, x):
        apply = torch.rand(len(x), 1, 1, 1, device=x.device) < 0.2
        return torch.where(apply & (x < 0.5), 1 - x, x)


def view(size, scale, blur, solarize=False):
    steps = [
        K.RandomResizedCrop((size, size), scale=scale, resample="bicubic"),
        K.RandomHorizontalFlip(),
        BrightnessContrast(),
        Gray(),
        K.RandomGaussianBlur((23, 23), (0.1, 2.0), p=blur),
    ]
    return nn.Sequential(*steps, *([Solarize()] if solarize else []))


def load(model, state):
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state)


def cosine(step, total, start, end):
    return end + (start - end) * 0.5 * (1 + math.cos(math.pi * step / total))


def dino_loss(student, teacher, center):
    student = (student / STUDENT_TEMP).chunk(2 + LOCAL_CROPS)
    teacher = F.softmax((teacher - center) / TEACHER_TEMP, dim=-1).chunk(2)
    losses = [
        torch.sum(-t * F.log_softmax(s, dim=-1), dim=-1).mean()
        for i, t in enumerate(teacher)
        for j, s in enumerate(student)
        if i != j
    ]
    return sum(losses) / len(losses)


def pretrain_ids(fraction):
    points = pd.read_csv(POINTS).query("split == 'pretrain'")
    return points.groupby("country").sample(frac=fraction, random_state=SEED).id.tolist()


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    source = torch.load(SOURCE, map_location="cpu", weights_only=False)
    student, teacher = Dino(drop_path=0.1).cuda(), Dino(drop_path=0.0).cuda()
    load(student, source["student"])
    load(teacher, source["teacher"])
    teacher.requires_grad_(False)
    center = source["dino_loss"]["center"].cuda()

    ids = pretrain_ids(args.fraction)
    loader = DataLoader(Seasons(ids), args.batch, shuffle=True, num_workers=args.workers,
                        drop_last=True, pin_memory=True, persistent_workers=True)
    global_one = view(224, (0.4, 1.0), blur=1.0).cuda()
    global_two = view(224, (0.4, 1.0), blur=0.1, solarize=True).cuda()
    local = view(96, (0.05, 0.4), blur=0.5).cuda()

    trainable = [p for p in student.parameters() if p.requires_grad]
    decay = [p for p in trainable if p.ndim > 1]
    no_decay = [p for p in trainable if p.ndim <= 1]
    optimizer = torch.optim.AdamW([{"params": decay}, {"params": no_decay, "weight_decay": 0.0}])
    last_layer = list(student.head.last_layer.parameters())

    print(f"{len(ids)} tiles, {len(loader)} steps per epoch, {args.steps} steps")
    step = 0
    while step < args.steps:
        for batch in loader:
            batch = batch.cuda(non_blocking=True)
            lr = args.lr * step / args.warmup if step < args.warmup else cosine(
                step - args.warmup, args.steps - args.warmup, args.lr, 1e-6)
            optimizer.param_groups[0]["lr"] = optimizer.param_groups[1]["lr"] = lr
            optimizer.param_groups[0]["weight_decay"] = cosine(step, args.steps, 0.04, 0.4)
            momentum = cosine(step, args.steps, 0.996, 1.0)

            with torch.no_grad():
                globals_ = [global_one(batch[:, 0]), global_two(batch[:, 1])]
                locals_ = local(batch[:, 2].repeat(LOCAL_CROPS, 1, 1, 1))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                teacher_out = teacher(globals_).float()
                student_out = student([torch.cat(globals_), locals_]).float()
            loss = dino_loss(student_out, teacher_out, center)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            for p in trainable:
                if p.grad is not None:
                    torch.nn.utils.clip_grad_norm_(p, 3.0)
            if step < len(loader):
                for p in last_layer:
                    p.grad = None
            optimizer.step()

            with torch.no_grad():
                for t, s in zip(teacher.parameters(), student.parameters()):
                    t.mul_(momentum).add_(s.detach(), alpha=1 - momentum)
                center.mul_(CENTER_MOMENTUM).add_(teacher_out.mean(0, keepdim=True), alpha=1 - CENTER_MOMENTUM)

            step += 1
            if step == 1 or step % 20 == 0:
                print(f"step {step} loss {loss.item():.4f} lr {lr:.2e} momentum {momentum:.5f}", flush=True)
            if step % args.save_every == 0 or step == args.steps:
                torch.save(teacher.backbone.state_dict(), CHECKPOINTS / f"{args.name}_step{step}.pt")
                torch.save(student.backbone.state_dict(), CHECKPOINTS / f"{args.name}_student_step{step}.pt")
            if step == args.steps:
                break


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    train(parser.parse_args())
