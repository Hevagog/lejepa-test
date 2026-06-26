import torch.nn as nn
import torchvision.transforms as T
from torchvision.datasets import Flowers102

from src.transform import LeJEPATransform
from torch.utils.data import DataLoader

from .configs import Config

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_backbone(cfg: Config, device: str) -> nn.Module:
    """Image classifier backbone with its classifier head stripped to emit 768-D embeddings."""
    backbone = cfg.backbone
    backbone.classifier[2] = nn.Identity()
    return backbone.to(device)


def build_train_loader(cfg: Config) -> DataLoader:
    dset = Flowers102(
        root=cfg.data_root,
        download=True,
        split="train",
        transform=LeJEPATransform(),
    )
    return DataLoader(
        dataset=dset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        drop_last=True,
        pin_memory=True,
    )


def build_eval_loader(cfg: Config) -> tuple[DataLoader, Flowers102]:
    eval_transform = T.Compose(
        [
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    test_dset = Flowers102(
        root=cfg.data_root, split="test", download=True, transform=eval_transform
    )
    loader = DataLoader(
        test_dset,
        batch_size=cfg.eval_batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
    )
    return loader, test_dset
