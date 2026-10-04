import os
import pickle
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.data import WeightedRandomSampler
from pathlib import Path
import wandb

# ==========================================
# 1. Dataset & Collator (恢复为单输入模式)
# ==========================================
class NHIRDSupConDataset(Dataset):
    def __init__(self, data_file: Path, block_size: int):
        super().__init__()
        print(f"Loading data from {data_file}...")
        raw_data = pickle.load(open(data_file, 'rb'))
        self.block_size = block_size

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
        # 恢复使用单窗口的 input_ids 和 positions
        input_ids = [torch.tensor(data["input_ids"]).type(torch.int64) for data in batch]
        positions = [torch.tensor(data["positions"]).type(torch.int64) for data in batch]
        labels = [torch.tensor(data["label"]).type(torch.int64) for data in batch]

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

def get_supcon_dataloader(data_file_path: str, batch_size: int, num_workers: int, block_size: int, is_train: bool) -> DataLoader:
    dataset = NHIRDSupConDataset(Path(data_file_path), block_size)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=dataset.collator,
        num_workers=num_workers,
        shuffle=is_train,
        pin_memory=True,
        drop_last=is_train
    )
    # if is_train:
    #     # --- 解决类别不平衡的核心代码 ---
    #     # 1. 提取所有样本的 label
    #     labels = [s["label"] for s in dataset.samples]

    #     # 2. 计算 Label 0 和 Label 1 的数量
    #     class_counts = torch.bincount(torch.tensor(labels))

    #     # 3. 计算权重：数量越少的类，权重越大
    #     class_weights = 1.0 / class_counts.float()

    #     # 4. 给每一个样本分配权重
    #     sample_weights = [class_weights[l] for l in labels]

    #     # 5. 创建加权采样器 (replacement=True 允许重复采样少数类)
    #     sampler = WeightedRandomSampler(
    #         weights=sample_weights,
    #         num_samples=len(sample_weights), # 保持 Epoch 大小不变
    #         replacement=True
    #     )

    #     # 注意：使用了 sampler 之后，shuffle 必须设为 False (因为 sampler 已经自带打乱和抽取了)
    #     return DataLoader(
    #         dataset,
    #         batch_size=batch_size,
    #         collate_fn=dataset.collator,
    #         num_workers=num_workers,
    #         sampler=sampler,      # <--- 注入采样器
    #         pin_memory=True,
    #         drop_last=True
    #     )
    # else:
    #     # 验证集不需要平衡，保持原样看真实分布的表现
    #     return DataLoader(
    #         dataset,
    #         batch_size=batch_size,
    #         collate_fn=dataset.collator,
    #         num_workers=num_workers,
    #         shuffle=False,
    #         pin_memory=True,
    #         drop_last=False
    #     )

# ==========================================
# 2. Medical Encoder (保持不变)
# ==========================================



# class AttentionPooling(nn.Module):
#     def __init__(self, hidden_dim):
#         super().__init__()
#         self.att = nn.Linear(hidden_dim, 1)

#     def forward(self, x, mask=None):
#         # x: [B, T, H]

#         score = self.att(x).squeeze(-1)  # [B, T]

#         if mask is not None:
#             score = score.masked_fill(mask, -1e9)

#         weight = torch.softmax(score, dim=1)  # attention weights

#         pooled = (x * weight.unsqueeze(-1)).sum(dim=1)

#         return pooled


# class MedicalEncoderV2(nn.Module):
#     def __init__(
#         self,
#         vocab_size,
#         hidden_dim=256,
#         num_layers=4,
#         nhead=8,
#         max_len=4096,
#         dropout=0.1
#     ):
#         super().__init__()

#         self.token_embedding = nn.Embedding(
#             vocab_size,
#             hidden_dim,
#             padding_idx=0
#         )

#         self.pos_embedding = nn.Embedding(
#             max_len,
#             hidden_dim
#         )

#         encoder_layer = nn.TransformerEncoderLayer(
#             d_model=hidden_dim,
#             nhead=nhead,
#             dim_feedforward=hidden_dim * 4,
#             dropout=dropout,
#             batch_first=True
#         )

#         self.transformer = nn.TransformerEncoder(
#             encoder_layer,
#             num_layers=num_layers
#         )

#         self.pool = AttentionPooling(hidden_dim)

#         self.layernorm = nn.LayerNorm(hidden_dim)

#     def forward(self, input_ids, positions):

#         # padding mask
#         mask = (input_ids == 0)

#         token_emb = self.token_embedding(input_ids)
#         pos_emb = self.pos_embedding(positions)

#         x = token_emb + pos_emb

#         x = self.layernorm(x)

#         x = self.transformer(
#             x,
#             src_key_padding_mask=mask
#         )

#         pooled = self.pool(x, mask)

#         return F.normalize(pooled, dim=-1)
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
# 3. Supervised Contrastive Loss (全新核心)
# ==========================================
# class SupervisedContrastiveLoss(nn.Module):
#     def __init__(self, temperature=0.07):
#         super().__init__()
#         self.temperature = temperature

#     def forward(self, features, labels):
#         """
#         features: [Batch_size, Hidden_dim] (每个病人的向量)
#         labels: [Batch_size] (每个病人的标签 0或1)
#         """
#         device = features.device
#         batch_size = features.shape[0]

#         # 1. 扩充标签维度以计算相等矩阵
#         labels = labels.contiguous().view(-1, 1)
#         # mask[i, j] = 1 代表病人 i 和 病人 j 标签相同 (互为正例)
#         mask = torch.eq(labels, labels.T).float().to(device)

#         # 2. 计算余弦相似度矩阵 [B, B]
#         anchor_dot_contrast = torch.div(torch.matmul(features, features.T), self.temperature)

#         # 稳定性优化：减去最大值防止指数爆炸
#         logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
#         logits = anchor_dot_contrast - logits_max.detach()

#         # 3. 屏蔽自己和自己的相似度 (对角线清零)
#         logits_mask = torch.scatter(
#             torch.ones_like(mask), 1, torch.arange(batch_size).view(-1, 1).to(device), 0
#         )
#         mask = mask * logits_mask # 只保留非自身的正例

#         # 4. 计算 InfoNCE 的 Log 概率
#         exp_logits = torch.exp(logits) * logits_mask
#         log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-9)

#         # 5. 计算当前 Batch 的 Loss
#         mask_sum = mask.sum(1)
#         # 防止某个样本在 Batch 里孤独一人(没有同类)，引发除以 0
#         mask_sum = torch.where(mask_sum == 0, torch.ones_like(mask_sum), mask_sum)

#         # 只把正样本的概率加起来求均值
#         mean_log_prob_pos = (mask * log_prob).sum(1) / mask_sum
#         loss = - mean_log_prob_pos

#         return loss.mean()

class AsymmetricSupConLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        device = features.device
        batch_size = features.shape[0]

        # 1. 计算相似度与基础 Mask (和之前一样)
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)

        anchor_dot_contrast = torch.div(torch.matmul(features, features.T), self.temperature)
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        logits_mask = torch.scatter(
            torch.ones_like(mask), 1, torch.arange(batch_size).view(-1, 1).to(device), 0
        )
        mask = mask * logits_mask

        # 2. 计算 InfoNCE (和之前一样)
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-9)

        mask_sum = mask.sum(1)
        mask_sum = torch.where(mask_sum == 0, torch.ones_like(mask_sum), mask_sum)

        # 获取每个 Anchor 的独立 Loss
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask_sum
        loss_per_anchor = - mean_log_prob_pos

        # ==========================================
        # 3. 核心魔法：非对称掩码 (Asymmetric Masking)
        # ==========================================
        # 找出哪些病人是标签 1
        positive_anchors_mask = (labels.squeeze() == 1).float()

        # 只把标签为 1 的病人的 Loss 纳入最终优化目标！
        # 标签为 0 的病人的 Loss 被乘以 0 直接丢弃，它们不再互相吸引！
        if positive_anchors_mask.sum() > 0:
            loss = (loss_per_anchor * positive_anchors_mask).sum() / positive_anchors_mask.sum()
        else:
            # 极端情况兜底：如果这个 Batch 碰巧一个 1 都没有 (概率极低)
            loss = loss_per_anchor.mean()

        return loss

# 辅助函数：统计 Batch 内部的 Pair 数量
def print_batch_stats(labels):
    n1 = (labels == 1).sum().item()
    n0 = (labels == 0).sum().item()
    pos_1_pairs = n1 * (n1 - 1)
    pos_0_pairs = n0 * (n0 - 1)
    pos_pairs = n1 * (n1 - 1) + n0 * (n0 - 1)
    neg_pairs = n1 * n0 * 2
    wandb.log({
        "pairs/positive_pairs": pos_pairs,
        "pairs/negative_pairs": neg_pairs,
        "pos_1_pairs": pos_1_pairs,
        "pos_0_pairs": pos_0_pairs,
    })
    print()
    print(f"    [Batch Info] Label 1: {n1}, Label 0: {n0} | Positive Pairs: {pos_pairs}, Negative Pairs: {neg_pairs}")

# ==========================================
# 4. 预训练主循环
# ==========================================
def pretrain_supcon_pipeline(data_dir, vocab_size, block_size=256, batch_size=128, epochs=10, lr=1e-4):
    wandb.init(
        project="medical-supcon-pretrain",
        name="transformer_supcon_pancreatic",
        config={
            "architecture": "TransformerEncoder",
            "task": "Medical Representation Learning",
            "loss": "Asymmetric SupCon",
            "vocab_size": vocab_size,
            "block_size": block_size,
            "batch_size": batch_size,
            "epochs": epochs,
            "lr": lr,
            "temperature": 0.07,
        }
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Starting SupCon Pre-training on device: {device}")

    train_path = os.path.join(data_dir, "train_pure_text.pkl")
    valid_path = os.path.join(data_dir, "valid_pure_text.pkl")

    train_loader = get_supcon_dataloader(train_path, batch_size, num_workers=4, block_size=block_size, is_train=True)
    valid_loader = get_supcon_dataloader(valid_path, batch_size, num_workers=4, block_size=block_size, is_train=False)

    encoder = MedicalEncoder(vocab_size=vocab_size).to(device)
    wandb.watch(encoder, log="gradients", log_freq=200)
    criterion = AsymmetricSupConLoss(temperature=0.07)
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=lr, weight_decay=1e-4)

    best_valid_loss = float('inf')

    for epoch in range(epochs):
        # --- 训练阶段 ---
        encoder.train()
        train_loss = 0.0

        for batch_idx, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            positions = batch["positions"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()

            # 单次前向传播，得到 Batch 内所有病人的表征
            features = encoder(input_ids, positions)

            # 计算 SupCon Loss
            loss = criterion(features, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            positive_ratio = (labels == 1).float().mean().item()

            wandb.log({
                "train/batch_loss": loss.item(),
                "train/positive_ratio": positive_ratio,
            })

            if (batch_idx + 1) % 50 == 0:
                print(f"  Epoch {epoch+1} | Batch {batch_idx+1}/{len(train_loader)} | Loss: {loss.item():.4f}")
                # 打印其中一个 Batch 的 Pair 统计信息
                if (batch_idx + 1) % 200 == 0:
                    print_batch_stats(labels)


            if batch_idx % 200 == 0:
                sim_matrix = torch.matmul(features, features.T).detach().cpu().numpy()
                wandb.log({
                    "similarity/heatmap": wandb.Image(sim_matrix)
                })

            sim = torch.matmul(features, features.T)
            same = (labels.unsqueeze(1) == labels.unsqueeze(0)).float()
            diff = 1 - same
            intra_sim = (sim * same).sum() / same.sum()
            inter_sim = (sim * diff).sum() / diff.sum()
            wandb.log({
                "similarity/intra_class": intra_sim.item(),
                "similarity/inter_class": inter_sim.item()
            })

            embedding_norm = features.norm(dim=1).mean().item()
            wandb.log({
                "embedding/mean_norm": embedding_norm
            })

        avg_train_loss = train_loss / len(train_loader)

        # --- 验证阶段 ---
        encoder.eval()
        valid_loss = 0.0
        with torch.no_grad():
            for batch in valid_loader:
                input_ids = batch["input_ids"].to(device)
                positions = batch["positions"].to(device)
                labels = batch["labels"].to(device)

                features = encoder(input_ids, positions)
                loss = criterion(features, labels)
                valid_loss += loss.item()

        avg_valid_loss = valid_loss / len(valid_loader)

        print(f"\n📊 Epoch [{epoch+1}/{epochs}] Summary:")
        print(f"   Train Loss: {avg_train_loss:.4f} | Valid Loss: {avg_valid_loss:.4f}")
        wandb.log({
            "train/epoch_loss": avg_train_loss,
            "valid/loss": avg_valid_loss,
            "epoch": epoch + 1
        })

        if avg_valid_loss < best_valid_loss:
            best_valid_loss = avg_valid_loss
            save_path = "best_supcon_medical_encoder_hyper.pth"
            torch.save(encoder.state_dict(), save_path)
            wandb.save(save_path)
            print(f"   🌟 Valid loss improved! Model saved to {save_path}\n")

        if epoch % 1 == 0:
            table = wandb.Table(columns=["embedding", "label"])
            emb = features.detach().cpu().numpy()
            lab = labels.detach().cpu().numpy()
            for i in range(min(200, len(emb))):
                table.add_data(emb[i], int(lab[i]))
            wandb.log({"embedding/projector": table})

    print("🎉 SupCon Pre-training Complete!")
    wandb.finish()
    return encoder

if __name__ == "__main__":
    YOUR_IDS_FILE_PATH = "/data/user_data/stevenz3/cancer_pancreatic"
    YOUR_VOCAB_SIZE = 200000

    BLOCK_SIZE = 2048

    # BATCH_SIZE 往上开 (比如 128, 256, 512)
    BATCH_SIZE = 128

    pretrain_supcon_pipeline(
        data_dir=YOUR_IDS_FILE_PATH,
        vocab_size=YOUR_VOCAB_SIZE,
        block_size=BLOCK_SIZE,
        batch_size=BATCH_SIZE,
        epochs=10
    )
