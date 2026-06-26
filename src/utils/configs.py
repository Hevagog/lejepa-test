from dataclasses import dataclass, field
from torchvision.models import convnext_tiny

import torch


@dataclass
class Config:
    backbone = convnext_tiny(weights=None)
    data_root: str = "./dset"
    epochs: int = 10
    batch_size: int = 32
    eval_batch_size: int = 128
    num_workers: int = 4
    lr: float = 1e-3
    weight_decay: float = 0.05
    lambd: float = 0.05
    device: str = field(
        default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu"
    )
