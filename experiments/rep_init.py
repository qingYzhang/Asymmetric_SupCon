import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np

# ==========================================
# 1. Dataset Pipeline (Temporal Sampling)
# ==========================================
class NHIRDContrastiveDataset(Dataset):
    def __init__(self, patient_data, vocab_size, max_seq_len=64):
        """
        patient_data: 包含 patient_id, history (visits序列), label 的列表
        """
        self.patient_data = patient_data
        self.max_seq_len = max_seq_len
        self.vocab_size = vocab_size
        self.valid_samples = self._prepare_samples()

    def _prepare_samples(self):
        samples = []
        for patient in self.patient_data:
            history = patient.get("history", [])
            # 过滤掉记录太少的患者，无法构建 Temporal Window
            if len(history) < 4:
                continue

            # 模拟 Temporal Window Sampling (例如 Anchor: 最后31天, Pos: 前一个31天)
            # 这里简化为 index 的切分，实际中可以用真实的时间戳(days)来切
            anchor_window = history[-2:]   # 最后两次 visit
            positive_window = history[-4:-2] # 倒数第三、四次 visit

            # 将 window 转化为 input_ids 和 positions (模拟你现有的 pre_tk)
            anchor_ids, anchor_pos = self._mock_tokenize(anchor_window)
            pos_ids, pos_pos = self._mock_tokenize(positive_window)

            samples.append({
                "anchor_ids": anchor_ids,
                "anchor_pos": anchor_pos,
                "pos_ids": pos_ids,
                "pos_pos": pos_pos,
                "label": patient["label"],
                "patient_id": patient["patient_id"]
            })
        return samples

    def _mock_tokenize(self, window):
        # 这是一个 mock 函数，替代你的 pre_tk.history_to_ids_sequence
        # 实际使用时替换为你自己的 tokenizer
        flat_ids = [code for visit in window for code in visit][:self.max_seq_len]
        positions = list(range(len(flat_ids)))

        # Padding
        pad_len = self.max_seq_len - len(flat_ids)
        ids = flat_ids + [0] * pad_len
        pos = positions + [0] * pad_len
        return ids, pos

    def __len__(self):
        return len(self.valid_samples)

    def __getitem__(self, idx):
        s = self.valid_samples[idx]
        return {
            "anchor_ids": torch.tensor(s["anchor_ids"], dtype=torch.long),
            "anchor_pos": torch.tensor(s["anchor_pos"], dtype=torch.long),
            "pos_ids": torch.tensor(s["pos_ids"], dtype=torch.long),
            "pos_pos": torch.tensor(s["pos_pos"], dtype=torch.long),
            "label": torch.tensor(s["label"], dtype=torch.long)
        }

# ==========================================
# 2. Medical Encoder (Representation Model)
# ==========================================
class MedicalEncoder(nn.Module):
    def __init__(self, vocab_size, hidden_dim=256, num_layers=4, nhead=8):
        super().__init__()
        # Token embedding
        self.token_embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=0)
        # Position embedding (相对/绝对位置)
        self.pos_embedding = nn.Embedding(512, hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim*4,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, input_ids, positions):
        # [Batch, Seq_len, Hidden]
        x = self.token_embedding(input_ids) + self.pos_embedding(positions)

        # Transformer 处理
        # 可以加入 padding_mask 防止 attention 注意到 pad token (0)
        mask = (input_ids == 0)
        out = self.transformer(x, src_key_padding_mask=mask)

        # Mean Pooling 聚合整个 Window 的特征
        # 实际操作中，最好只 mean 有效的 token（排除 padding）
        valid_lens = (~mask).sum(dim=1, keepdim=True).clamp(min=1)
        out = (out * (~mask).unsqueeze(-1)).sum(dim=1) / valid_lens

        # Contrastive Learning 必备：L2 归一化投影到单位球面上
        return F.normalize(out, p=2, dim=-1)

# ==========================================
# 3. Label-Weighted InfoNCE Loss
# ==========================================
class LabelWeightedContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.07, diff_label_weight=1.5):
        """
        引入了你提到的 Label Weighting 和 Hard Negative 概念：
        - 不同 label 的患者，作为 Negative sample 时，惩罚权重更大 (diff_label_weight=1.5)
        """
        super().__init__()
        self.temperature = temperature
        self.diff_label_weight = diff_label_weight

    def forward(self, z_anchor, z_pos, labels):
        device = z_anchor.device
        batch_size = z_anchor.shape[0]

        # 1. 拼接表示 [2B, D] 和标签 [2B]
        z = torch.cat([z_anchor, z_pos], dim=0)
        labels_concat = torch.cat([labels, labels], dim=0)

        # 2. 计算全局相似度矩阵 [2B, 2B]
        sim_matrix = torch.matmul(z, z.T) / self.temperature

        # 3. 屏蔽对角线（自己和自己的相似度）
        mask = ~torch.eye(2 * batch_size, dtype=torch.bool, device=device)
        sim_matrix = sim_matrix[mask].view(2 * batch_size, -1) # 形狀: [2B, 2B-1]

        # 4. 构建 Label Weighting 矩阵 (如果 label 不同，权重设为 1.5)
        label_matrix = labels_concat.unsqueeze(0) != labels_concat.unsqueeze(1)
        label_matrix = label_matrix[mask].view(2 * batch_size, -1)

        weights = torch.ones_like(sim_matrix)
        weights[label_matrix] = self.diff_label_weight

        # 5. 计算分子 (Anchor 和 Positive 的相似度)
        pos_sim = torch.sum(z_anchor * z_pos, dim=-1) / self.temperature
        # 为了匹配 2B 的维度，分子也是对应的 [anchor->pos, pos->anchor]
        pos_sim = torch.cat([pos_sim, pos_sim], dim=0)

        # 6. 计算加权后的分母
        exp_sim = torch.exp(sim_matrix) * weights
        denominator = exp_sim.sum(dim=1)

        # 7. InfoNCE 计算
        loss = -torch.log(torch.exp(pos_sim) / denominator)
        return loss.mean()

# ==========================================
# 4. Training Loop (落地训练)
# ==========================================
def train_pipeline():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 模拟构建一些假数据 (基于你 NHIRD 的特征)
    # vocab 假设有 10000 种疾病/药物 codes
    vocab_size = 10000
    mock_data = [
        {"patient_id": i, "history": [[np.random.randint(1, vocab_size) for _ in range(5)] for _ in range(6)], "label": np.random.randint(0, 2)}
        for i in range(100) # 100 个患者
    ]

    # 初始化 Dataset & DataLoader
    dataset = NHIRDContrastiveDataset(mock_data, vocab_size=vocab_size, max_seq_len=64)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True, drop_last=True)

    # 初始化 Model, Loss, Optimizer
    encoder = MedicalEncoder(vocab_size=vocab_size, hidden_dim=256, num_layers=4).to(device)
    criterion = LabelWeightedContrastiveLoss(temperature=0.07, diff_label_weight=1.5)
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=3e-4, weight_decay=1e-4)

    # 训练循环
    epochs = 5
    encoder.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch_idx, batch in enumerate(dataloader):
            # 获取数据
            anchor_ids = batch["anchor_ids"].to(device)
            anchor_pos = batch["anchor_pos"].to(device)
            pos_ids = batch["pos_ids"].to(device)
            pos_pos = batch["pos_pos"].to(device)
            labels = batch["label"].to(device)

            # 前向传播 (Encoder)
            z_anchor = encoder(anchor_ids, anchor_pos)
            z_pos = encoder(pos_ids, pos_pos)

            # 计算损失 (Label Weighted Contrastive)
            loss = criterion(z_anchor, z_pos, labels)

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs} | Avg Loss: {total_loss/len(dataloader):.4f}")

    print("Pre-training complete! The encoder is ready for downstream tasks.")
    return encoder

# 运行 Pipeline
if __name__ == "__main__":
    trained_encoder = train_pipeline()
