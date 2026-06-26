import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.lejepa import LeJEPA
from src.transform import LeJEPATransform
from src.utils import (
    Config,
    build_train_loader,
    build_backbone,
    evaluate,
)


def train(backbone: nn.Module, loader: DataLoader, cfg: Config) -> None:
    optimizer = AdamW(backbone.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    num_global = LeJEPATransform.num_global_views

    for epoch in tqdm(range(cfg.epochs)):
        backbone.train()
        loop = tqdm(loader, desc=f"Epoch [{epoch + 1}/{cfg.epochs}]")

        for batch_views, _ in loop:
            batch_views = [view.to(cfg.device) for view in batch_views]
            global_views = batch_views[:num_global]
            local_views = batch_views[num_global:]

            optimizer.zero_grad()
            with torch.autocast(device_type=cfg.device, dtype=torch.bfloat16):
                loss = LeJEPA(
                    global_views,
                    local_views,
                    lambd=cfg.lambd,
                    model=backbone,
                    bs=cfg.batch_size,
                )
            loss.backward()
            optimizer.step()

        loop.set_postfix(loss=f"{loss.item():.4f}")


def run(cfg: Config | None = None) -> nn.Module:
    cfg = cfg or Config()
    backbone = build_backbone(cfg, cfg.device)
    train_loader = build_train_loader(cfg)
    train(backbone, train_loader, cfg)
    evaluate(backbone, cfg)
    return backbone
