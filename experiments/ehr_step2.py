import os
import json
import torch
import pickle
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import math

# ==========================================
# 1. 放入你的 MedicalEncoder 结构 (必须保持一致)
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
# 2. 批量特征提取函数 (Batch Feature Extractor)
# ==========================================
def extract_features_from_split(encoder, split_data, block_size=256, batch_size=128, device="cuda"):
    """
    将包含 input_ids 和 positions 的列表，通过 Encoder 转换为 256 维特征矩阵
    """
    input_ids_list = split_data["input_ids"]
    positions_list = split_data["positions"]

    # 注意：你的 test set 可能没有包在 dict 里，这里兼容一下
    if isinstance(split_data, list):
        input_ids_list = [item["input_ids"] for item in split_data]
        positions_list = [item["positions"] for item in split_data]
        labels_list = [item["label"] for item in split_data]
    else:
        labels_list = split_data["labels"]

    all_features = []
    num_batches = math.ceil(len(input_ids_list) / batch_size)

    with torch.no_grad():
        for i in range(num_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, len(input_ids_list))

            batch_ids = input_ids_list[start_idx:end_idx]
            batch_pos = positions_list[start_idx:end_idx]

            # 动态 Padding
            max_len = min(block_size, max(len(s) for s in batch_ids))

            def pad_right(x, pad_id=0, is_pos=False):
                x_tensor = torch.tensor(x, dtype=torch.int64)
                n = max_len - len(x_tensor)
                if n > 0:
                    return torch.cat((x_tensor, torch.full((n,), pad_id, dtype=torch.int64)))
                else:
                    x_tensor[max_len-1] = 2 if not is_pos else x_tensor[max_len-2] + 1
                    return x_tensor[:max_len]

            padded_ids = torch.stack([pad_right(x, pad_id=0, is_pos=False) for x in batch_ids]).to(device)
            padded_pos = torch.stack([pad_right(x, pad_id=0, is_pos=True) for x in batch_pos]).to(device)

            # 获取 256 维特征
            features = encoder(padded_ids, padded_pos)
            all_features.append(features.cpu().numpy())

    if len(all_features) == 0:
        return np.array([]), np.array(labels_list)

    return np.vstack(all_features), np.array(labels_list)

# ==========================================
# 3. 主转换 Pipeline
# ==========================================
def convert_dataset_to_features(raw_pkl_path, weights_path, output_pkl_path, vocab_size=200000):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Loading Pre-trained MedicalEncoder from {weights_path}...")

    encoder = MedicalEncoder(vocab_size=vocab_size).to(device)
    encoder.load_state_dict(torch.load(weights_path, map_location=device))
    encoder.eval() # 必须设为 eval 模式

    print(f"📦 Loading raw all_shot_data from {raw_pkl_path}...")
    with open(raw_pkl_path, "rb") as f:
        raw_datasets = pickle.load(f)

    feature_datasets = {}

    for key, value in raw_datasets.items():
        if key == "test":
            print("🔬 Extracting features for TEST set...")
            features, labels = extract_features_from_split(encoder, value, device=device)
            feature_datasets["test"] = {"features": features, "labels": labels}
        else:
            shot_k = key
            print(f"🔬 Extracting features for K-Shot: {shot_k}...")
            feature_datasets[shot_k] = {}
            for repeat_idx, repeat_data in tqdm(value.items(), desc=f"Repeats for {shot_k}"):

                train_f, train_l = extract_features_from_split(encoder, repeat_data["train_k"], device=device)
                val_f, val_l = extract_features_from_split(encoder, repeat_data["val_k"], device=device)

                feature_datasets[shot_k][repeat_idx] = {
                    "train_k": {"features": train_f, "labels": train_l},
                    "val_k": {"features": val_f, "labels": val_l}
                }

    print(f"✅ Conversion complete! Saving feature dataset to {output_pkl_path}...")
    os.makedirs(os.path.dirname(output_pkl_path), exist_ok=True)
    with open(output_pkl_path, "wb") as f:
        pickle.dump(feature_datasets, f)

if __name__ == "__main__":
    # 你的原始数据字典 (带有 input_ids)
    RAW_DATA_PKL = "all_shot_data.pkl"

    # 你的对比学习预训练权重
    WEIGHTS_PATH = "/data/user_data/stevenz3/rep_learn/best_supcon_medical_encoder_hyper.pth"

    # 输出给 sklearn 用的特征字典 (你需要把这个文件路径喂给你同学的脚本)
    OUTPUT_DATA_PKL = "benchmark_0.7/hypertension/all_shot_datasets_NHIRD.pkl"

    convert_dataset_to_features(
        raw_pkl_path=RAW_DATA_PKL,
        weights_path=WEIGHTS_PATH,
        output_pkl_path=OUTPUT_DATA_PKL,
        vocab_size=200000
    )
