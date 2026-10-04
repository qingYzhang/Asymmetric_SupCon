import os
import pickle
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import wandb

# ==========================================
# 1. Dataset & Collator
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
# 3. Supervised Contrastive Loss
# ==========================================
class AsymmetricSupConLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        device = features.device
        batch_size = features.shape[0]

        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)

        anchor_dot_contrast = torch.div(torch.matmul(features, features.T), self.temperature)
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        logits_mask = torch.scatter(
            torch.ones_like(mask), 1, torch.arange(batch_size).view(-1, 1).to(device), 0
        )
        mask = mask * logits_mask

        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-9)

        mask_sum = mask.sum(1)
        mask_sum = torch.where(mask_sum == 0, torch.ones_like(mask_sum), mask_sum)

        mean_log_prob_pos = (mask * log_prob).sum(1) / mask_sum
        loss_per_anchor = - mean_log_prob_pos

        positive_anchors_mask = (labels.squeeze() == 1).float()

        if positive_anchors_mask.sum() > 0:
            loss = (loss_per_anchor * positive_anchors_mask).sum() / positive_anchors_mask.sum()
        else:
            loss = loss_per_anchor.mean()

        return loss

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
def pretrain_supcon_pipeline(args):
    # 动态生成 project 名字和 run 名字
    wandb.init(
        project=args.wandb_project,
        name=f"supcon_{args.task}_2048_new",
        config=vars(args) # 自动记录所有 argparse 参数
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Starting SupCon Pre-training for task [{args.task}] on device: {device}")

    # 创建输出文件夹
    os.makedirs(args.out_dir, exist_ok=True)

    train_path = os.path.join(args.data_dir, "train_pure_text.pkl")
    valid_path = os.path.join(args.data_dir, "valid_pure_text.pkl")

    train_loader = get_supcon_dataloader(train_path, args.batch_size, num_workers=4, block_size=args.block_size, is_train=True)
    valid_loader = get_supcon_dataloader(valid_path, args.batch_size, num_workers=4, block_size=args.block_size, is_train=False)

    encoder = MedicalEncoder(vocab_size=args.vocab_size).to(device)
    wandb.watch(encoder, log="gradients", log_freq=200)
    criterion = AsymmetricSupConLoss(temperature=args.temperature)
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=args.lr, weight_decay=1e-4)

    best_valid_loss = float('inf')

    # 动态设置权重保存路径
    save_path = os.path.join(args.out_dir, f"best_supcon_encoder_{args.task}.pth")

    for epoch in range(args.epochs):
        # --- 训练阶段 ---
        encoder.train()
        train_loss = 0.0

        for batch_idx, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            positions = batch["positions"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            features = encoder(input_ids, positions)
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
                if (batch_idx + 1) % 200 == 0:
                    print_batch_stats(labels)

            if batch_idx % 200 == 0:
                sim_matrix = torch.matmul(features, features.T).detach().cpu().numpy()
                wandb.log({"similarity/heatmap": wandb.Image(sim_matrix)})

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
            wandb.log({"embedding/mean_norm": embedding_norm})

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

        print(f"\n📊 Epoch [{epoch+1}/{args.epochs}] Summary:")
        print(f"   Train Loss: {avg_train_loss:.4f} | Valid Loss: {avg_valid_loss:.4f}")
        wandb.log({
            "train/epoch_loss": avg_train_loss,
            "valid/loss": avg_valid_loss,
            "epoch": epoch + 1
        })

        if avg_valid_loss < best_valid_loss:
            best_valid_loss = avg_valid_loss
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
    parser = argparse.ArgumentParser(description="SupCon Pre-training for Medical Encoder")

    # 核心任务参数
    parser.add_argument("--task", type=str, required=True, help="Name of the task (e.g., hypertension_1y)")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to the dataset directory")
    parser.add_argument("--out_dir", type=str, default="./checkpoints", help="Directory to save the trained models")

    # 模型和训练超参数
    parser.add_argument("--vocab_size", type=int, default=200000)
    parser.add_argument("--block_size", type=int, default=2048)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=0.07)

    # Wandb 参数
    parser.add_argument("--wandb_project", type=str, default="medical-supcon-pretrain", help="Wandb project name")

    args = parser.parse_args()
    pretrain_supcon_pipeline(args)
