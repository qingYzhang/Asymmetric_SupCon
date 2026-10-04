import os
import pickle
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import numpy as np

# 聚类与可视化依赖
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. Dataset & DataLoader (与你之前的完全一致)
# ==========================================
class DiseaseTaskDataset(Dataset):
    def __init__(self, data_file: Path, block_size: int):
        super().__init__()
        print(f"Loading data for clustering from {data_file}...")
        raw_data = pickle.load(open(data_file, 'rb'))
        self.block_size = block_size

        self.samples = []
        for item in raw_data:
            if isinstance(item, list):
                self.samples.extend(item)
            elif item is not None:
                self.samples.append(item)
        print(f"Loaded {len(self.samples)} samples.")

    def __getitem__(self, idx):
        return self.samples[idx]

    def __len__(self):
        return len(self.samples)

    def collator(self, batch):
        input_ids = [torch.tensor(data["input_ids"]).type(torch.int64) for data in batch]
        positions = [torch.tensor(data["positions"]).type(torch.int64) for data in batch]
        labels = [torch.tensor(data["label"]).type(torch.float32) for data in batch]

        max_len = min(self.block_size, max(len(s) for s in input_ids))

        def pad_right(x, pad_id=0, is_pos=False):
            n = max_len - len(x)
            if n > 0:
                return torch.cat((x, torch.full((n,), pad_id, dtype=x.dtype)))
            else:
                x[max_len-1] = 2 if not is_pos else x[max_len-2] + 1
                return x[:max_len]

        padded_ids = torch.stack([pad_right(x, pad_id=0, is_pos=False) for x in input_ids])
        padded_pos = torch.stack([pad_right(x, pad_id=0, is_pos=True) for x in positions])

        return {
            'input_ids': padded_ids,
            'positions': padded_pos,
            'labels': torch.stack(labels)
        }

def get_task_dataloader(data_file_path: str, batch_size: int, num_workers: int, block_size: int) -> DataLoader:
    dataset = DiseaseTaskDataset(Path(data_file_path), block_size)
    return DataLoader(
        dataset, batch_size=batch_size, collate_fn=dataset.collator,
        num_workers=num_workers, shuffle=False, pin_memory=True
    )

# ==========================================
# 2. Medical Encoder
# ==========================================
class MedicalEncoder(nn.Module):
    def __init__(self, vocab_size, hidden_dim=256, num_layers=4, nhead=8):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=0)
        self.pos_embedding = nn.Embedding(4096, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=nhead, dim_feedforward=hidden_dim*4, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, input_ids, positions):
        x = self.token_embedding(input_ids) + self.pos_embedding(positions)
        mask = (input_ids == 0)
        out = self.transformer(x, src_key_padding_mask=mask)
        valid_lens = (~mask).sum(dim=1, keepdim=True).clamp(min=1)
        out = (out * (~mask).unsqueeze(-1)).sum(dim=1) / valid_lens
        return F.normalize(out, p=2, dim=-1)

# ==========================================
# 3. Clustering 主程序
# ==========================================
def clustering_pipeline(data_dir, pretrained_weights_path, vocab_size, block_size=256, batch_size=256, n_clusters=2):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Starting Clustering Pipeline on {device}")

    # 为了画图更快，我们通常在 valid 或 test 集上做聚类分析
    data_path = os.path.join(data_dir, "valid_pure_text.pkl")
    dataloader = get_task_dataloader(data_path, batch_size, num_workers=4, block_size=block_size)

    # 加载预训练 Encoder
    encoder = MedicalEncoder(vocab_size=vocab_size).to(device)
    if os.path.exists(pretrained_weights_path):
        print(f"Loading weights from {pretrained_weights_path}...")
        encoder.load_state_dict(torch.load(pretrained_weights_path, map_location=device))
    else:
        raise FileNotFoundError("必须提供预训练好的 Encoder 权重！")

    encoder.eval()
    all_embeddings = []
    all_labels = []

    print("🧩 正在通过 Encoder 提取高维特征 (Embeddings)...")
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            positions = batch["positions"].to(device)
            labels = batch["labels"].numpy()

            z = encoder(input_ids, positions)
            all_embeddings.append(z.cpu().numpy())
            all_labels.extend(labels)

    X = np.concatenate(all_embeddings, axis=0)
    y_true = np.array(all_labels)

    # ---------------------------------------------------------
    # 策略 A: 全局聚类 (评估 0 和 1 是否被完美分开了)
    # ---------------------------------------------------------
    print(f"\n🔬 执行 K-Means 聚类 (K={n_clusters})...")
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    y_pred_clusters = kmeans.fit_predict(X)

    print("\n📊 === 聚类评估报告 (Clustering Evaluation) ===")

    # 1. 内部评估 (不依赖真实标签，衡量特征空间质量)
    sil_score = silhouette_score(X, y_pred_clusters)
    db_index = davies_bouldin_score(X, y_pred_clusters)
    ch_score = calinski_harabasz_score(X, y_pred_clusters)
    print("[内部评估 - 空间紧凑度]")
    print(f"  * Silhouette Score (越接近1越好) : {sil_score:.4f}")
    print(f"  * Davies-Bouldin Index (越小越好): {db_index:.4f}")
    print(f"  * Calinski-Harabasz  (越大越好)  : {ch_score:.4f}")

    # 2. 外部评估 (对比真实 Label 0/1)
    ari_score = adjusted_rand_score(y_true, y_pred_clusters)
    nmi_score = normalized_mutual_info_score(y_true, y_pred_clusters)
    print("\n[外部评估 - 与真实标签的对齐度]")
    print(f"  * Adjusted Rand Index (ARI) : {ari_score:.4f}")
    print(f"  * Normalized Mutual Info(NMI): {nmi_score:.4f}")

    # ---------------------------------------------------------
    # 降维可视化 (t-SNE)
    # ---------------------------------------------------------
    print("\n🎨 正在运行 t-SNE 降维 (可能需要一两分钟)...")
    # 如果样本量太大 (>1万)，t-SNE 会很慢，可以考虑下采样画图
    sample_limit = 5000
    if len(X) > sample_limit:
        print(f"   样本量较大，随机抽取 {sample_limit} 个样本进行画图以加速...")
        idx = np.random.choice(len(X), sample_limit, replace=False)
        X_plot = X[idx]
        y_true_plot = y_true[idx]
        y_cluster_plot = y_pred_clusters[idx]
    else:
        X_plot, y_true_plot, y_cluster_plot = X, y_true, y_pred_clusters

    tsne = TSNE(n_components=2, perplexity=30, random_state=42)
    X_2d = tsne.fit_transform(X_plot)

    # 画图：左图展示真实标签，右图展示聚类结果
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    # 左图：真实标签
    sns.scatterplot(x=X_2d[:, 0], y=X_2d[:, 1], hue=y_true_plot, palette='Set1', s=15, alpha=0.7, ax=ax1)
    ax1.set_title("t-SNE colored by True Labels (0=Control, 1=Disease)")

    # 右图：K-Means 聚类结果
    sns.scatterplot(x=X_2d[:, 0], y=X_2d[:, 1], hue=y_cluster_plot, palette='Set2', s=15, alpha=0.7, ax=ax2)
    ax2.set_title(f"t-SNE colored by K-Means Clusters (K={n_clusters})")

    plt.tight_layout()
    plt.savefig("clustering_analysis.png", dpi=300)
    print("✅ 分析完成！可视化图表已保存为 'clustering_analysis.png'")

if __name__ == "__main__":
    clustering_pipeline(
        data_dir="/data/user_data/stevenz3/standard_spark_split/disease_screening_post_discharge_dataset_hypertension_1y",
        pretrained_weights_path="/data/user_data/stevenz3/rep_learn/best_supcon_medical_encoder_hyper.pth",
        vocab_size=200000,
        block_size=256,
        batch_size=256,  # Inference 可以开大点
        n_clusters=2     # 先设为 2，看 0 和 1 能不能完美分开
    )
