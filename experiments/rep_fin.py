import os
import pickle
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
import numpy as np
import wandb

# ==========================================
# 1. 下游任务 Dataset 与 DataLoader
# ==========================================
# 这里的输入只需单个 Window (不需要 Anchor 和 Positive 区分了)
class DiseaseTaskDataset(Dataset):
    def __init__(self, data_file: Path, block_size: int):
        super().__init__()
        print(f"Loading downstream task data from {data_file}...")
        raw_data = pickle.load(open(data_file, 'rb'))
        self.block_size = block_size

        self.samples = []
        for item in raw_data:
            if isinstance(item, list):
                self.samples.extend(item)
            elif item is not None:
                self.samples.append(item)
        print(f"Loaded {len(self.samples)} samples for fine-tuning.")

    def __getitem__(self, idx):
        return self.samples[idx]

    def __len__(self):
        return len(self.samples)

    def collator(self, batch):
        # 提取数据 (假设你的预处理把下游任务的 key 设为了 input_ids)
        input_ids = [torch.tensor(data["input_ids"]).type(torch.int64) for data in batch]
        positions = [torch.tensor(data["positions"]).type(torch.int64) for data in batch]
        labels = [torch.tensor(data["label"]).type(torch.float32) for data in batch] # 二分类用 float32

        max_len = min(self.block_size, max(len(s) for s in input_ids))

        def pad_right(x, pad_id=0, is_pos=False):
            n = max_len - len(x)
            if n > 0:
                return torch.cat((x, torch.full((n,), pad_id, dtype=x.dtype)))
            else:
                # 假设 2 是 <EOS>
                x[max_len-1] = 2 if not is_pos else x[max_len-2] + 1
                return x[:max_len]

        padded_ids = torch.stack([pad_right(x, pad_id=0, is_pos=False) for x in input_ids])
        padded_pos = torch.stack([pad_right(x, pad_id=0, is_pos=True) for x in positions])

        return {
            'input_ids': padded_ids,
            'positions': padded_pos,
            'labels': torch.stack(labels)
        }

def get_task_dataloader(data_file_path: str, batch_size: int, num_workers: int, block_size: int, is_train: bool) -> DataLoader:
    dataset = DiseaseTaskDataset(Path(data_file_path), block_size)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=dataset.collator,
        num_workers=num_workers,
        shuffle=is_train,
        pin_memory=True,
        drop_last=is_train
    )

# ==========================================
# 2. 复原你的 MedicalEncoder (必须与预训练完全一致)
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
# ==========================================
# 3. 下游分类器 (Encoder + MLP Head)
# ==========================================
class MedicalClassifier(nn.Module):
    def __init__(self, pretrained_encoder, hidden_dim=256):
        super().__init__()
        self.encoder = pretrained_encoder

        # 分类头：两层 MLP 加 Dropout 防止过拟合
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, 1) # 输出 1 维 Logit 供 BCEWithLogitsLoss 使用
        )

    def forward(self, input_ids, positions):
        # 1. 通过预训练 Encoder 获取患者表征向量 (Embedding)
        patient_embedding = self.encoder(input_ids, positions)

        # 2. 通过 MLP 预测疾病概率对数 (Logits)
        logits = self.classifier(patient_embedding)
        return logits.squeeze(-1) # [Batch_size]

# ==========================================
# 4. 微调训练主循环
# ==========================================
def fine_tune_pipeline(data_dir, pretrained_weights_path, vocab_size, block_size=256, batch_size=64, epochs=15):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Starting Fine-tuning on device: {device}")
    wandb.init(
        project="medical-disease-classification",
        name="encoder_finetune",
        config={
            "batch_size": batch_size,
            "epochs": epochs,
            "block_size": block_size,
            "encoder_lr": 1e-6,
            "classifier_lr": 1e-4,
            "weight_decay": 1e-4,
        }
    )

    # 1. 准备数据
    train_path = os.path.join(data_dir, "train_pure_text.pkl")
    valid_path = os.path.join(data_dir, "valid_pure_text.pkl")

    train_loader = get_task_dataloader(train_path, batch_size, num_workers=4, block_size=block_size, is_train=True)
    valid_loader = get_task_dataloader(valid_path, batch_size, num_workers=4, block_size=block_size, is_train=False)

    # 2. 加载预训练的 Encoder 并组装 Classifier
    encoder = MedicalEncoder(vocab_size=vocab_size)

    if os.path.exists(pretrained_weights_path):
        print(f"Loading pre-trained weights from {pretrained_weights_path}...")
        encoder.load_state_dict(torch.load(pretrained_weights_path, map_location=device))
    else:
        print("⚠️ Warning: Pre-trained weights not found. Training from scratch!")

    model = MedicalClassifier(encoder).to(device)
    wandb.watch(
        model,
        log="gradients",
        log_freq=200
    )

    # 3. 处理类别不平衡 (根据你实际数据的患病率调整 pos_weight)
    # 假设负样本(正常)是正样本(患病)的 5 倍，pos_weight 设为 5.0
    pos_weight = torch.tensor([5.0]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # 优化器分配不同的学习率：Encoder 学习率极低，Classifier 学习率正常
    optimizer = torch.optim.AdamW([
        {'params': model.encoder.parameters(), 'lr': 1e-6},     # 微调 Encoder
        {'params': model.classifier.parameters(), 'lr': 1e-4}   # 正常训练分类头
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs
    )
    best_auroc = 0.0
    warmup_epochs = 3
    # 4. 训练与验证
    for param in model.encoder.parameters():
        param.requires_grad = False
    for epoch in range(epochs):
        # --- 训练阶段 ---
        if epoch == warmup_epochs:
            print("🔥 Unfreezing encoder for fine-tuning")

            for param in model.encoder.parameters():
                param.requires_grad = True
        model.train()
        train_loss = 0.0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            positions = batch["positions"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            logits = model(input_ids, positions)

            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

            wandb.log({
                "train/batch_loss": loss.item(),
                "train/positive_ratio": (labels == 1).float().mean().item(),
                "train/lr_encoder": optimizer.param_groups[0]["lr"],
                "train/lr_classifier": optimizer.param_groups[1]["lr"]
            })

        avg_train_loss = train_loss / len(train_loader)

        # --- 验证阶段 ---
        model.eval()
        valid_loss = 0.0
        all_labels = []
        all_probs = []

        with torch.no_grad():
            emb = model.encoder(input_ids, positions)
            wandb.log({
                "embedding/norm": emb.norm(dim=1).mean().item()
            })
            for batch in valid_loader:
                input_ids = batch["input_ids"].to(device)
                positions = batch["positions"].to(device)
                labels = batch["labels"].to(device)

                logits = model(input_ids, positions)
                loss = criterion(logits, labels)
                valid_loss += loss.item()

                # 使用 Sigmoid 将 Logits 转为概率 [0, 1] 供指标计算
                probs = torch.sigmoid(logits)
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())

        avg_valid_loss = valid_loss / len(valid_loader)

        # 计算医疗指标
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)
        all_preds = (all_probs > 0.5).astype(int)

        try:
            auroc = roc_auc_score(all_labels, all_probs)
            pr_auc = average_precision_score(all_labels, all_probs)
            f1 = f1_score(all_labels, all_preds)
        except ValueError:
            # 捕获验证集中只有一种类别导致无法计算 AUROC 的情况
            auroc, pr_auc, f1 = 0.0, 0.0, 0.0

        print(f"\n📊 Epoch [{epoch+1}/{epochs}] Summary:")
        print(f"   Loss   | Train: {avg_train_loss:.4f} | Valid: {avg_valid_loss:.4f}")
        print(f"   Metric | AUROC: {auroc:.4f} | PR-AUC: {pr_auc:.4f} | F1: {f1:.4f}")

        # 根据 AUROC 保存最佳模型
        if auroc > best_auroc:
            best_auroc = auroc
            save_path = "best_disease_classifier.pth"
            torch.save(model.state_dict(), save_path)
            print(f"🌟 AUROC improved! Model saved to {save_path}\n")
            wandb.log({
                "best/AUROC": best_auroc
            })

            wandb.save(save_path)

        wandb.log({
            "epoch": epoch + 1,
            "train/loss": avg_train_loss,
            "valid/loss": avg_valid_loss,
            "valid/AUROC": auroc,
            "valid/PR_AUC": pr_auc,
            "valid/F1": f1
        })
        scheduler.step()
    print("🎉 Fine-tuning Complete!")
    wandb.finish()

if __name__ == "__main__":
    # 执行下游任务微调
    fine_tune_pipeline(
        data_dir="/data/user_data/stevenz3/standard_spark_split/disease_screening_post_discharge_dataset_hypertension_1y",
        pretrained_weights_path="/data/user_data/stevenz3/rep_learn/best_supcon_medical_encoder_hyper.pth", # 对比学习训练出来的权重
        vocab_size=200000,
        block_size=256,  # dataloader 里的截断长度
        batch_size=64,
        epochs=15
    )
