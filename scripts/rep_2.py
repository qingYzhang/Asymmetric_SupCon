import os
import pickle
import argparse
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
# 2. MedicalEncoder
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
# 3. 下游分类器
# ==========================================
class MedicalClassifier(nn.Module):
    def __init__(self, pretrained_encoder, hidden_dim=256):
        super().__init__()
        self.encoder = pretrained_encoder
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, input_ids, positions):
        patient_embedding = self.encoder(input_ids, positions)
        logits = self.classifier(patient_embedding)
        return logits.squeeze(-1)

# ==========================================
# 4. 微调训练主循环
# ==========================================
def fine_tune_pipeline(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Starting Fine-tuning for task [{args.task}] on device: {device}")

    # Wandb 动态命名
    wandb.init(
        project=args.wandb_project,
        name=f"finetune_{args.task}_2048_new",
        config=vars(args)
    )

    os.makedirs(args.out_dir, exist_ok=True)
    save_path = os.path.join(args.out_dir, f"best_classifier_{args.task}.pth")

    train_path = os.path.join(args.data_dir, "train_pure_text.pkl")
    valid_path = os.path.join(args.data_dir, "valid_pure_text.pkl")

    train_loader = get_task_dataloader(train_path, args.batch_size, num_workers=4, block_size=args.block_size, is_train=True)
    valid_loader = get_task_dataloader(valid_path, args.batch_size, num_workers=4, block_size=args.block_size, is_train=False)

    encoder = MedicalEncoder(vocab_size=args.vocab_size)

    if args.pretrained_weights and os.path.exists(args.pretrained_weights):
        print(f"Loading pre-trained weights from {args.pretrained_weights}...")
        encoder.load_state_dict(torch.load(args.pretrained_weights, map_location=device))
    elif args.pretrained_weights:
        raise FileNotFoundError(f"Pre-trained weights not found: {args.pretrained_weights}")
    else:
        print("Training from scratch")

    model = MedicalClassifier(encoder).to(device)
    wandb.watch(model, log="gradients", log_freq=200)

    pos_weight = torch.tensor([args.pos_weight]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW([
        {'params': model.encoder.parameters(), 'lr': args.encoder_lr},
        {'params': model.classifier.parameters(), 'lr': args.classifier_lr}
    ], weight_decay=1e-4)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    best_auroc = 0.0

    for param in model.encoder.parameters():
        param.requires_grad = False

    for epoch in range(args.epochs):
        # --- 训练阶段 ---
        if epoch == args.warmup_epochs:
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
            wandb.log({"embedding/norm": emb.norm(dim=1).mean().item()})

            for batch in valid_loader:
                input_ids = batch["input_ids"].to(device)
                positions = batch["positions"].to(device)
                labels = batch["labels"].to(device)

                logits = model(input_ids, positions)
                loss = criterion(logits, labels)
                valid_loss += loss.item()

                probs = torch.sigmoid(logits)
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())

        avg_valid_loss = valid_loss / len(valid_loader)

        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)
        all_preds = (all_probs > 0.5).astype(int)

        try:
            auroc = roc_auc_score(all_labels, all_probs)
            pr_auc = average_precision_score(all_labels, all_probs)
            f1 = f1_score(all_labels, all_preds)
        except ValueError:
            auroc, pr_auc, f1 = 0.0, 0.0, 0.0

        print(f"\n📊 Epoch [{epoch+1}/{args.epochs}] Summary:")
        print(f"   Loss   | Train: {avg_train_loss:.4f} | Valid: {avg_valid_loss:.4f}")
        print(f"   Metric | AUROC: {auroc:.4f} | PR-AUC: {pr_auc:.4f} | F1: {f1:.4f}")

        if auroc > best_auroc:
            best_auroc = auroc
            torch.save(model.state_dict(), save_path)
            print(f"🌟 AUROC improved! Model saved to {save_path}\n")
            wandb.log({"best/AUROC": best_auroc})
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

def test_pipeline(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🧪 Running Test for task [{args.task}] on device: {device}")

    wandb.init(
        project=args.wandb_project,
        name=f"test_{args.task}_pretrained",
        config=vars(args)
    )

    test_path = os.path.join(args.data_dir, "test_pure_text.pkl")

    test_loader = get_task_dataloader(
        test_path,
        args.batch_size,
        num_workers=4,
        block_size=args.block_size,
        is_train=False
    )

    # load model
    encoder = MedicalEncoder(vocab_size=args.vocab_size)
    model = MedicalClassifier(encoder).to(device)

    ckpt_path = os.path.join(args.out_dir, f"best_classifier_{args.task}.pth")
    print(f"Loading model from {ckpt_path}")
    model.load_state_dict(torch.load(ckpt_path, map_location=device))

    model.eval()

    all_labels = []
    all_probs = []

    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            positions = batch["positions"].to(device)
            labels = batch["labels"].to(device)

            logits = model(input_ids, positions)
            probs = torch.sigmoid(logits)

            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    all_preds = (all_probs > 0.5).astype(int)

    auroc = roc_auc_score(all_labels, all_probs)
    pr_auc = average_precision_score(all_labels, all_probs)
    f1 = f1_score(all_labels, all_preds)

    print("\n📊 Test Results")
    print(f"AUROC : {auroc:.4f}")
    print(f"PR-AUC: {pr_auc:.4f}")
    print(f"F1    : {f1:.4f}")

    wandb.log({
        "test/AUROC": auroc,
        "test/PR_AUC": pr_auc,
        "test/F1": f1
    })

    wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tuning for Downstream Disease Classification")

    # 核心任务参数
    parser.add_argument("--task", type=str, required=True, help="Name of the task (e.g., hypertension_1y)")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to the downstream task dataset directory")
    parser.add_argument("--pretrained_weights", type=str, default="", help="Path to pre-trained encoder weights (.pth); omit to train from scratch")
    parser.add_argument("--out_dir", type=str, default="./checkpoints", help="Directory to save the fine-tuned models")

    # 模型和训练超参数
    parser.add_argument("--vocab_size", type=int, default=200000)
    parser.add_argument("--block_size", type=int, default=2048)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--warmup_epochs", type=int, default=3, help="Epochs before unfreezing encoder")
    parser.add_argument("--encoder_lr", type=float, default=1e-6)
    parser.add_argument("--classifier_lr", type=float, default=1e-4)
    parser.add_argument("--pos_weight", type=float, default=5.0, help="Weight for positive class in BCE loss")

    # Wandb 参数
    parser.add_argument("--wandb_project", type=str, default="medical-disease-classification", help="Wandb project name")
    parser.add_argument("--mode", type=str, default="train", choices=["train", "test"])

    args = parser.parse_args()
    if args.mode == "train":
        fine_tune_pipeline(args)
    else:
        test_pipeline(args)
