import os
import argparse
import json
import pickle
import pandas as pd
import numpy as np
from datetime import timedelta
from sklearn.model_selection import train_test_split

# ==========================================
# 1. Tokenization Helpers
# ==========================================
def map_age_to_token(age):
    if pd.isna(age): return None
    if age < 5: return "_<5y"
    if age >= 100: return "_>100y"
    lower = int((age // 5) * 5)
    upper = lower + 5
    return f"_{lower}-{upper}y"

def map_gender_to_token(gender):
    if gender == 'M': return "SEX_M"
    if gender == 'F': return "SEX_F"
    return "SEX_U"

def visit_to_day_token(days_diff):
    """Replace with your actual vocab day-delta mapping logic"""
    if days_diff <= 30: return "DAY_0_30"
    if days_diff <= 90: return "DAY_30_90"
    if days_diff <= 365: return "DAY_90_365"
    return "DAY_GT_365"

# ==========================================
# 2. Sequence Builder
# ==========================================
def history_to_ids_sequence(history, vocab, unk_id=10216):
    visit_ids_sequence = []
    visit_pos_sequence = [0, 0] # Reserved for Gender and Age

    prev_visit_date = None

    for i, visit in enumerate(history):
        cur_visit_date = visit["admittime"]
        codes = visit.get("mapped_icd9", [])
        ids = [vocab.get(code, unk_id) for code in codes]

        if i == 0:
            ids = [vocab.get("SEP", 1)] + ids
        else:
            visit_day_interval = (cur_visit_date - prev_visit_date).days
            visit_day_code = visit_to_day_token(visit_day_interval)
            ids = [vocab.get(visit_day_code, vocab.get("SEP", 1))] + ids

        prev_visit_date = cur_visit_date

        visit_ids_sequence.extend(ids)
        visit_pos_sequence.extend([i + 1] * len(ids))

    age_code = map_age_to_token(history[0]["calculated_age"])
    visit_ids_sequence = [vocab.get(age_code, unk_id)] + visit_ids_sequence

    gender_code = map_gender_to_token(history[0]["gender"])
    visit_ids_sequence = [vocab.get(gender_code, unk_id)] + visit_ids_sequence

    visit_ids_sequence.append(vocab.get("EOS", 2))
    visit_pos_sequence.append(visit_pos_sequence[-1] + 1)

    return visit_ids_sequence, visit_pos_sequence

# ==========================================
# 3. Main Data Builder
# ==========================================
def build_mimic_task_dataset(
    task_type: str,
    mimic_dir: str,
    mapping_csv: str,
    vocab_json: str,
    output_dir: str,
    history_len_years: int = 5,
    readmission_window: int = 30
):
    print(f"🚀 Building dataset for task: {task_type}")

    with open(vocab_json, 'r') as f:
        vocab = json.load(f)["code2idx"]

    mapping_df = pd.read_csv(mapping_csv, dtype=str)
    mapping_df['icd10cm'] = mapping_df['icd10cm'].str.replace('.', '', regex=False)
    mapping_df['icd9cm'] = mapping_df['icd9cm'].str.replace('.', '', regex=False)
    icd10_to_icd9 = dict(zip(mapping_df['icd10cm'], mapping_df['icd9cm']))

    # Load core tables from .csv.gz
    # To these lines (adding .gz):
    patients = pd.read_csv(os.path.join(mimic_dir, "patients.csv.gz"), parse_dates=['dod'])
    admissions = pd.read_csv(os.path.join(mimic_dir, "admissions.csv.gz"), parse_dates=['admittime', 'dischtime'])
    diagnoses = pd.read_csv(os.path.join(mimic_dir, "diagnoses_icd.csv.gz"), dtype={'icd_code': str})

    df = admissions.merge(patients[['subject_id', 'gender', 'anchor_age', 'anchor_year', 'dod']], on='subject_id', how='left')
    df['calculated_age'] = df['anchor_age'] + (df['admittime'].dt.year - df['anchor_year'])

    diagnoses['icd_code'] = diagnoses['icd_code'].str.replace('.', '', regex=False)
    diagnoses['mapped_icd9'] = diagnoses.apply(
        lambda r: icd10_to_icd9.get(r['icd_code'], None) if r['icd_version'] == 10 else r['icd_code'],
        axis=1
    )
    diagnoses = diagnoses.dropna(subset=['mapped_icd9']).sort_values(by=['hadm_id', 'seq_num'])

    grouped_diagnoses = diagnoses.groupby('hadm_id')['mapped_icd9'].apply(list).reset_index()
    df = df.merge(grouped_diagnoses, on='hadm_id', how='inner')

    df = df.sort_values(by=['subject_id', 'admittime'])
    samples = []

    for patient_id, group in df.groupby('subject_id'):
        history = group.to_dict('records')
        # print(history)
        for idx in range(len(history)):
            visit = history[idx]
            label = None
            skip_sample = False

            # TASK 1: Long Length of Stay
            if task_type == "long_length_of_stay":
                los_days = (visit['dischtime'] - visit['admittime']).total_seconds() / (24 * 3600)
                if los_days < 1.0:
                    skip_sample = True
                else:
                    label = 1 if los_days >= 7.0 else 0

            # TASK 2: Readmission
            elif task_type == "readmission":
                if idx == len(history) - 1:
                    skip_sample = True
                else:
                    next_visit = history[idx + 1]
                    time_diff = (next_visit['admittime'] - visit['admittime']).days

                    if time_diff == 0:
                        skip_sample = True
                    else:
                        label = 1 if time_diff <= readmission_window else 0

            # TASK 3: Mortality
            elif task_type == "mortality":
                if pd.notna(visit['dod']):
                    days_to_death = (visit['dod'] - visit['admittime']).days
                    if days_to_death < 0:
                        skip_sample = True
                    else:
                        label = 1 if days_to_death <= 90 else 0
                else:
                    label = 0

            if skip_sample or label is None:
                continue

            cutoff_date = visit['admittime'] - timedelta(days=history_len_years * 365)
            case_history = [h for h in history[:idx+1] if h['admittime'] >= cutoff_date]

            input_ids, positions = history_to_ids_sequence(case_history, vocab)
            print(f"Input IDs: {input_ids}")
            print(f"Positions: {positions}")
            print(f"Label: {label}")
            print(f"case_history: {case_history}")
            samples.append({
                "patient_id": patient_id,
                "input_ids": input_ids,
                "positions": positions,
                "label": float(label)
            })

    print(f"Total valid samples: {len(samples)}")
    print(f"Positive Ratio ({task_type}): {np.mean([s['label'] for s in samples]):.4f}")

    print("5. Splitting and Saving Data...")

    # 提取 labels 用于分层抽样 (stratify)
    labels = [s["label"] for s in samples]

    # 第一次拆分：80% 训练集，20% 验证+测试集
    train_samples, test_valid_samples, train_labels, test_valid_labels = train_test_split(
        samples, labels, test_size=0.2, stratify=labels, random_state=42
    )

    # 第二次拆分：将 20% 的数据对半拆分为 10% 验证集和 10% 测试集
    valid_samples, test_samples, valid_labels, test_labels = train_test_split(
        test_valid_samples, test_valid_labels, test_size=0.5, stratify=test_valid_labels, random_state=42
    )

    print(f"Split sizes -> Train: {len(train_samples)}, Valid: {len(valid_samples)}, Test: {len(test_samples)}")

    # 创建保存目录
    task_out_dir = os.path.join(output_dir, task_type)
    os.makedirs(task_out_dir, exist_ok=True)

    # 保存为对应的 pkl 文件
    with open(os.path.join(task_out_dir, "train_pure_text.pkl"), 'wb') as f:
        pickle.dump(train_samples, f)

    with open(os.path.join(task_out_dir, "valid_pure_text.pkl"), 'wb') as f:
        pickle.dump(valid_samples, f)

    with open(os.path.join(task_out_dir, "test_pure_text.pkl"), 'wb') as f:
        pickle.dump(test_samples, f)

    print(f"✅ Saved Train, Valid, and Test datasets to {task_out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build MIMIC-IV task datasets")
    parser.add_argument("--mimic_dir", required=True, help="Path to the licensed MIMIC-IV hosp directory")
    parser.add_argument("--mapping_csv", required=True, help="ICD-10 to ICD-9 GEM mapping CSV")
    parser.add_argument("--vocab_json", required=True, help="Code vocabulary JSON")
    parser.add_argument("--output_dir", default="./downstream_data/mimic_tasks")
    parser.add_argument("--tasks", nargs="+", default=["long_length_of_stay", "readmission", "mortality"])
    parser.add_argument("--history_len_years", type=int, default=5)
    parser.add_argument("--readmission_window", type=int, default=30)
    args = parser.parse_args()
    for task in args.tasks:
        build_mimic_task_dataset(
            task_type=task,
            mimic_dir=args.mimic_dir,
            mapping_csv=args.mapping_csv,
            vocab_json=args.vocab_json,
            output_dir=args.output_dir,
            history_len_years=args.history_len_years,
            readmission_window=args.readmission_window,
        )
