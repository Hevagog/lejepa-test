import torch
import umap
import torchvision.transforms as T
import matplotlib.pyplot as plt


def visualize_retrieval(query_idx, X, dataset, k=5):
    query_feat = X[query_idx].unsqueeze(0)  # (1, 768)

    similarities = torch.mm(query_feat, X.T).squeeze(0)  # (Num_Images,)

    # Get the top-k highest similarity scores (excluding the query itself)
    scores, indices = torch.topk(similarities, k + 1)

    _, axes = plt.subplots(1, k + 1, figsize=(15, 3))

    inv_norm = T.Compose(
        [
            T.Normalize(mean=[0.0, 0.0, 0.0], std=[1 / 0.229, 1 / 0.224, 1 / 0.225]),
            T.Normalize(mean=[-0.485, -0.456, -0.406], std=[1.0, 1.0, 1.0]),
            T.ToPILImage(),
        ]
    )

    for i, ax in enumerate(axes):
        idx = indices[i].item()
        img, label = dataset[idx]
        img_display = inv_norm(img)

        ax.imshow(img_display)
        ax.axis("off")
        if i == 0:
            ax.set_title(f"Query (Class {label})")
        else:
            ax.set_title(f"Match {i}\nScore: {scores[i]:.2f}")

    plt.tight_layout()
    plt.savefig("retrival_vis.jpg")


def visualize_embeddings(X, Y):
    reducer = umap.UMAP(
        n_neighbors=15,
        min_dist=0.1,
        metric="cosine",
        random_state=42,
    )
    X_2d = reducer.fit_transform(X)

    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(
        X_2d[:, 0], X_2d[:, 1], c=Y, cmap="tab10", alpha=0.7, edgecolors="w", s=50
    )

    legend1 = plt.legend(*scatter.legend_elements(), title="Flower Classes")
    plt.gca().add_artist(legend1)

    plt.title("UMAP Visualization of LeJEPA Embeddings (10 Classes)")
    plt.axis("off")
    plt.savefig("embeddings_vis.jpg")
