import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.utils import (
    visualize_embeddings,
    visualize_retrieval,
    Config,
    build_eval_loader,
)


@torch.no_grad()
def extract_features(
    backbone: nn.Module, loader: DataLoader, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """L2-normalized frozen-backbone embeddings and their labels for the whole loader."""
    backbone.eval()
    all_features, all_labels = [], []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        all_features.append(backbone(images).cpu())
        all_labels.append(labels)

    X = torch.cat(all_features, dim=0)  # (Num_Images, 768)
    Y = torch.cat(all_labels, dim=0)  # (Num_Images,)
    X = torch.nn.functional.normalize(X, p=2, dim=1)
    return X, Y


def evaluate(
    backbone: nn.Module,
    cfg: Config,
    query_idx: int = 21,
    num_vis_classes: int = 10,
) -> None:
    """Qualitative evaluation: nearest-neighbor retrieval + UMAP embedding plot."""
    loader, test_dset = build_eval_loader(cfg)
    X, Y = extract_features(backbone, loader, cfg.device)

    visualize_retrieval(query_idx, X, test_dset)

    subset_classes = torch.unique(Y)[:num_vis_classes]
    mask = torch.isin(Y, subset_classes)
    visualize_embeddings(X[mask].numpy(), Y[mask].numpy())
