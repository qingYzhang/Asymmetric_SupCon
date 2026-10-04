import os
import pickle
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

# ==========================================
# 1. Contrastive Dataset & Collator
# ==========================================
class NHIRDContrastiveDataset(Dataset):
    def __init__(self, data_file: Path, block_size: int):
        super().__init__()
        print(f"Loading contrastive data from {data_file}...")
        raw_data = pickle.load(open(data_file, 'rb'))
        self.block_size = block_size

        # 展平数据（兼容 Spark 产生的 list of lists）
        self.samples = []
        for item in raw_data:
            if isinstance(item, list):
                self.samples.extend(item)
            elif item is not None:
                self.samples.append(item)
        print(f"Successfully loaded {len(self.samples)} valid samples.")

    def __getitem__(self, idx):
        return self.samples[idx]

    def __len__(self):
        return len(self.samples)

    def collator(self, batch):
        # 提取数据并转换为 Tensor
        anchor_ids = [torch.tensor(data["anchor_input_ids"]).type(torch.int64) for data in batch]
        anchor_pos = [torch.tensor(data["anchor_positions"]).type(torch.int64) for data in batch]

        pos_ids = [torch.tensor(data["positive_input_ids"]).type(torch.int64) for data in batch]
        pos_pos = [torch.tensor(data["positive_positions"]).type(torch.int64) for data in batch]

        labels = [torch.tensor(data["label"]).type(torch.int64) for data in batch]

        # 核心截断与 Padding 逻辑
        def pad_and_truncate(ids_list, pos_list):
            max_len = min(self.block_size, max(len(s) for s in ids_list))

            def pad_right(x, pad_id=0, is_pos=False):
                n = max_len - len(x)
                if n > 0:
                    return torch.cat((x, torch.full((n,), pad_id, dtype=x.dtype)))
                else:
                    # 截断时强制闭环: 假设 2 是 <EOS> 的 ID
                    x[max_len-1] = 2 if not is_pos else x[max_len-2] + 1
                    return x[:max_len]

            padded_ids = torch.stack([pad_right(x, pad_id=0, is_pos=False) for x in ids_list])
            padded_pos = torch.stack([pad_right(x, pad_id=0, is_pos=True) for x in pos_list])
            return padded_ids, padded_pos

        # 分别对 Anchor 和 Positive 分支进行处理
        padded_anchor_ids, padded_anchor_pos = pad_and_truncate(anchor_ids, anchor_pos)
        padded_pos_ids, padded_pos_pos = pad_and_truncate(pos_ids, pos_pos)

        return {
            'anchor_ids': padded_anchor_ids,
            'anchor_pos': padded_anchor_pos,
            'pos_ids': padded_pos_ids,
            'pos_pos': padded_pos_pos,
            'label': torch.stack(labels)
        }

def get_contrastive_dataloader(data_file_path: str, batch_size: int, num_workers: int, block_size: int, is_train: bool) -> DataLoader:
    dataset = NHIRDContrastiveDataset(Path(data_file_path), block_size)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=dataset.collator,
        num_workers=num_workers,
        shuffle=is_train,
        pin_memory=True,
        drop_last=is_train  # 训练集 drop_last，验证集可以不 drop
    )

# ==========================================
# 2. Medical Encoder
# ==========================================
class MedicalEncoder(nn.Module):
    def __init__(self, vocab_size, hidden_dim=256, num_layers=4, nhead=8):
        super().__init__()
        # padding_idx=0 确保 PAD token 不产生额外影响
        self.token_embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=0)
        self.pos_embedding = nn.Embedding(4096, hidden_dim) # 如果 block_size > 512，这里需要相应调大！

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

        # 掩码 Padding 部分
        mask = (input_ids == 0)
        out = self.transformer(x, src_key_padding_mask=mask)

        # 智能 Mean Pooling：只对非 Padding 的 Token 求均值
        valid_lens = (~mask).sum(dim=1, keepdim=True).clamp(min=1)
        out = (out * (~mask).unsqueeze(-1)).sum(dim=1) / valid_lens

        # 投影到单位球面 (Contrastive Learning 必备)
        return F.normalize(out, p=2, dim=-1)

# ==========================================
# 3. Label-Weighted InfoNCE Loss
# ==========================================
class LabelWeightedContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.07, diff_label_weight=1.5):
        super().__init__()
        self.temperature = temperature
        self.diff_label_weight = diff_label_weight

    def forward(self, z_anchor, z_pos, labels):
        device = z_anchor.device
        batch_size = z_anchor.shape[0]

        # 拼接表示和标签
        z = torch.cat([z_anchor, z_pos], dim=0)
        labels_concat = torch.cat([labels, labels], dim=0)

        # 相似度矩阵
        sim_matrix = torch.matmul(z, z.T) / self.temperature
        mask = ~torch.eye(2 * batch_size, dtype=torch.bool, device=device)
        sim_matrix = sim_matrix[mask].view(2 * batch_size, -1)

        # Label Weighting 矩阵 (不同 Label 的负样本惩罚更大)
        label_matrix = labels_concat.unsqueeze(0) != labels_concat.unsqueeze(1)
        label_matrix = label_matrix[mask].view(2 * batch_size, -1)

        weights = torch.ones_like(sim_matrix)
        weights[label_matrix] = self.diff_label_weight

        # 分子 (Anchor <-> Pos)
        pos_sim = torch.sum(z_anchor * z_pos, dim=-1) / self.temperature
        pos_sim = torch.cat([pos_sim, pos_sim], dim=0)

        # 分母
        exp_sim = torch.exp(sim_matrix) * weights
        denominator = exp_sim.sum(dim=1)

        loss = -torch.log(torch.exp(pos_sim) / denominator)
        return loss.mean()

# ==========================================
# 4. 预训练主循环
# ==========================================
def pretrain_contrastive_pipeline(data_dir, vocab_size, block_size=256, batch_size=64, epochs=10, lr=1e-4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Starting Contrastive Pre-training on device: {device}")

    # 1. 配置文件路径
    train_path = os.path.join(data_dir, "train_pure_text.pkl")
    valid_path = os.path.join(data_dir, "valid_pure_text.pkl")

    # 2. 初始化 DataLoaders
    train_loader = get_contrastive_dataloader(train_path, batch_size, num_workers=4, block_size=block_size, is_train=True)
    valid_loader = get_contrastive_dataloader(valid_path, batch_size, num_workers=4, block_size=block_size, is_train=False)

    # 3. 初始化模型、损失函数和优化器
    encoder = MedicalEncoder(vocab_size=vocab_size).to(device)
    criterion = LabelWeightedContrastiveLoss(temperature=0.07, diff_label_weight=1.5)
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=lr, weight_decay=1e-4)

    # 4. 训练循环
    best_valid_loss = float('inf')

    for epoch in range(epochs):
        # --- 训练阶段 ---
        encoder.train()
        train_loss = 0.0

        for batch_idx, batch in enumerate(train_loader):
            anchor_ids = batch["anchor_ids"].to(device)
            anchor_pos = batch["anchor_pos"].to(device)
            pos_ids = batch["pos_ids"].to(device)
            pos_pos = batch["pos_pos"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()
            if anchor_ids.max() >= YOUR_VOCAB_SIZE or pos_ids.max() >= YOUR_VOCAB_SIZE:
                print(f"🚨 Vocab out of bounds! Max token ID: {max(anchor_ids.max(), pos_ids.max())}")
            if anchor_pos.max() >= 4096 or pos_pos.max() >= 4096:
                print(f"🚨 Position out of bounds! Max pos ID: {max(anchor_pos.max(), pos_pos.max())}")

            z_anchor = encoder(anchor_ids, anchor_pos)
            z_pos = encoder(pos_ids, pos_pos)

            loss = criterion(z_anchor, z_pos, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

            if (batch_idx + 1) % 50 == 0:
                print(f"  Epoch {epoch+1} | Batch {batch_idx+1}/{len(train_loader)} | Loss: {loss.item():.4f}")

        avg_train_loss = train_loss / len(train_loader)

        # --- 验证阶段 ---
        encoder.eval()
        valid_loss = 0.0

        with torch.no_grad():
            for batch in valid_loader:
                anchor_ids = batch["anchor_ids"].to(device)
                anchor_pos = batch["anchor_pos"].to(device)
                pos_ids = batch["pos_ids"].to(device)
                pos_pos = batch["pos_pos"].to(device)
                labels = batch["label"].to(device)

                z_anchor = encoder(anchor_ids, anchor_pos)
                z_pos = encoder(pos_ids, pos_pos)

                loss = criterion(z_anchor, z_pos, labels)
                valid_loss += loss.item()

        avg_valid_loss = valid_loss / len(valid_loader)

        print(f"\n📊 Epoch [{epoch+1}/{epochs}] Summary:")
        print(f"   Train Loss: {avg_train_loss:.4f} | Valid Loss: {avg_valid_loss:.4f}")

        # 保存表现最好的模型权重
        if avg_valid_loss < best_valid_loss:
            best_valid_loss = avg_valid_loss
            save_path = "best_medical_encoder.pth"
            torch.save(encoder.state_dict(), save_path)
            print(f"   🌟 Valid loss improved! Model saved to {save_path}\n")
        else:
            print("\n")

    print("🎉 Contrastive Pre-training Complete! Head over to Stage 2 (Fine-tuning).")
    return encoder

if __name__ == "__main__":
    # ==========================================
    # Config
    # ==========================================
    YOUR_IDS_FILE_PATH = "/data/user_data/stevenz3/new_spark_split/cancer_screening_dataset_pancreatic_1"
    YOUR_VOCAB_SIZE = 200000

    # 如果 block_size > 512，
    # 同步修改 MedicalEncoder 里 pos_embedding 的最大长度
    BLOCK_SIZE = 256
    BATCH_SIZE = 64

    pretrain_contrastive_pipeline(
        data_dir=YOUR_IDS_FILE_PATH,
        vocab_size=YOUR_VOCAB_SIZE,
        block_size=BLOCK_SIZE,
        batch_size=BATCH_SIZE,
        epochs=10
    )
