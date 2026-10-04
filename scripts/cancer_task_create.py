#!/usr/bin/env python3
"""
Cancer Screening Task Dataset Creation Tool

This script creates cancer screening datasets from NHIRD patient data.
It supports three tokenization methods: default (pretokenize_code), Qwen (pretokenize_text_qwen), and BioGPT (pretokenize_text_biogpt).

Usage:
    spark-submit cancer_task_create.py --tokenizer_type=default --cancer_types pancreatic liver lung --time_window_years 1 3 5 --input_path=s3a://dataset/... [options]
    spark-submit cancer_task_create.py --tokenizer_type=qwen --cancer_types pancreatic --time_window_years 1 --input_path=s3a://dataset/... [options]
    spark-submit cancer_task_create.py --tokenizer_type=biogpt --cancer_types pancreatic --time_window_years 1 --input_path=s3a://dataset/... [options]

Arguments:
    --tokenizer_type: "default", "qwen", or "biogpt" (required)
    --cancer_types: Types of cancer - "pancreatic", "liver", "lung", "gastric", or "all" (can specify multiple, required)
    --input_path: Path to input patient data (required)
    --time_window_years: Years before cancer diagnosis to use for prediction (can specify multiple, required)
    --history_len_year: Years of history to include (default: 5)
    --threshold: Minimum number of cancer occurrences (default: 0)
    --include_no_matching: Include non-matched control patients (default: False)
    --cutoff_length: History cutoff length for non-matched patients (default: 10)
    --risk_only: Filter by risk level - "low", "high", "none", or combinations like "low,high" (default: "none")
    --drug_mapping_path: Path to drug mapping table (default: drug_mapping_table.json)
    --vocab_path: Path to vocabulary file (default: vocabulary.json)
    --icd_diag_mapping_path: Path to ICD diagnosis mapping (default: icd_diag_mapping_table.json)
    --icd_op_mapping_path: Path to ICD operation mapping (default: icd_op_mapping_table.json)
    --raw_output: Output raw case_history and label without tokenization (default: False)
    --sample: Sample n data points per task (default: None, output all data)
    --output_single_patient: Output each patient as a separate JSON file in local directory (default: False)
    --filter_cancer: Filter output by cancer status - "has_cancer" (label=1), "no_cancer" (label=0), or "default" (all) (default: "default")

Output paths are automatically generated:
    S3 mode (default):
        s3a://dataset/nhird_tasks_{tokenizer}/nhird_tasks_cancer_{risk_level}/cancer_screening_dataset_{cancer}_{year}[_pure_text][_raw][_has_cancer|_no_cancer][_sample{n}].json
        Examples:
            - Standard: cancer_screening_dataset_pancreatic_1.json
            - Raw output: cancer_screening_dataset_pancreatic_1_raw.json
            - Has cancer only: cancer_screening_dataset_pancreatic_1_has_cancer.json
            - No cancer only: cancer_screening_dataset_pancreatic_1_no_cancer.json
            - Sample 100: cancer_screening_dataset_pancreatic_1_sample100.json
            - Raw + Has cancer + Sample: cancer_screening_dataset_pancreatic_1_raw_has_cancer_sample100.json

    Local single patient mode (--output_single_patient):
        Creates a local directory with the same naming convention as S3 path (without path prefix and .json extension)
        Each patient is saved as a separate JSON file: {patient_id}.json
        Example directory: cancer_screening_dataset_pancreatic_1_raw_sample100/
        Example files: 12345.json, 67890.json, ...

Example: pythia tokenizer with low-risk negative controls (target controls)
spark-submit --master spark://ghjk3695-spark-master-30:7077 --executor-memory 128g --driver-memory 16g --conf spark.driver.maxResultSize=16g --conf "spark.ui.showConsoleProgress=True" --py-files cancer_task_create.py,pretokenize_code.py,pretokenize_text_qwen.py cancer_task_create.py --tokenizer_type pythia --cancer_types pancreatic,liver,lung --time_window_years 1 --risk_only low

"""

import json
import sys
import argparse
import os
from pyspark.sql import SparkSession
import datetime
import fnmatch
import re
import pickle
import pretokenize_code as pre_tk
import pretokenize_text_qwen as pre_tk_qwen
import pretokenize_text_biogpt as pre_tk_biogpt


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Create cancer screening task dataset')

    # Required arguments
    parser.add_argument('--tokenizer_type', type=str, required=True,
                       choices=['default', 'qwen', 'biogpt', 'pythia', 'mix_text'],
                       help='Type of tokenizer: default or qwen')
    parser.add_argument('--cancer_types', type=str, required=True,
                       help='Types of cancer to screen for (comma-separated, e.g., "pancreatic,liver,lung")')
    parser.add_argument('--time_window_years', type=str, required=True,
                       help='Years before cancer diagnosis to use for prediction (comma-separated, e.g., "1,2,3")')

    # Optional arguments
    parser.add_argument('--history_len_year', type=int, default=5,
                       help='Years of history to include')
    parser.add_argument('--threshold', type=int, default=0,
                       help='Minimum number of cancer occurrences')
    parser.add_argument('--include_no_matching', default=False, action='store_true',
                       help='Include non-matched control patients')
    parser.add_argument('--cutoff_length', type=int, default=10,
                       help='History cutoff length for non-matched patients')
    parser.add_argument('--risk_only', type=str, default="none",
                       help='Filter by risk level - can specify multiple with comma separation (e.g., "low,high")')
    parser.add_argument('--pure_text', type=str, default="false", choices=['true', 'false'],
                       help='Whether to return pure text instead of token IDs')

    # File paths
    parser.add_argument('--drug_mapping_path', type=str, default='drug_mapping_table.json',
                       help='Path to drug mapping table')
    parser.add_argument('--vocab_path', type=str, default='vocabulary.json',
                       help='Path to vocabulary file')
    parser.add_argument('--icd_diag_mapping_path', type=str, default='icd_diag_mapping_table.json',
                       help='Path to ICD diagnosis mapping')
    parser.add_argument('--icd_op_mapping_path', type=str, default='icd_op_mapping_table.json',
                       help='Path to ICD operation mapping')
    parser.add_argument('--input_path', type=str, required=True,
                       help='Path to input patient records accessible to Spark')
    parser.add_argument('--output_base_path', type=str, default='./dataset',
                       help='Base directory or URI for generated task data')

    # Output format
    parser.add_argument('--raw_output', action='store_true',
                       help='Output raw case_history and label without tokenization')
    parser.add_argument('--sample', type=int, default=None,
                       help='Sample n data points per task (default: None, output all data)')
    parser.add_argument('--output_single_patient', action='store_true',
                       help='Output each patient as a separate JSON file in local directory')
    parser.add_argument('--filter_cancer', type=str, default='default',
                       choices=['has_cancer', 'no_cancer', 'default'],
                       help='Filter output by cancer status: has_cancer (label=1), no_cancer (label=0), or default (all)')

    return parser.parse_args()


# Cancer code definitions
cancer_code_table = {
    "all": ["%d*" % (i) for i in range(140, 240)],
    "pancreatic": ["157*"],
    "liver": ["155*"],
    "lung": ["162*"],
    "gastric": ["151*"]
}


def generate_output_path(tokenizer_type, cancer_type, time_window_year, risk_only, pure_text, raw_output=False, sample=None, filter_cancer='default', output_base_path='./dataset'):
    """Generate output path based on tokenizer type, cancer type, year, and risk level"""
    # Base path
    base_path = output_base_path.rstrip('/')
    if tokenizer_type != "default":
        base_path = f"{base_path}/nhird_tasks_{tokenizer_type}"

    # Risk level suffix
    if risk_only == "low":
        risk_suffix = "_low_risk"
    elif risk_only == "high":
        risk_suffix = "_high_risk"
    else:
        risk_suffix = ""

    # Build the base output path
    output_path = f"{base_path}/nhird_tasks_cancer{risk_suffix}/cancer_screening_dataset_{cancer_type}_{time_window_year}"

    # Add pure_text suffix
    if pure_text:
        output_path += "_pure_text"

    # Add suffix for raw_output mode
    if raw_output:
        output_path += "_raw"

    # Add suffix for filter_cancer mode
    if filter_cancer == 'has_cancer':
        output_path += "_has_cancer"
    elif filter_cancer == 'no_cancer':
        output_path += "_no_cancer"

    # Add suffix for sample mode
    if sample:
        output_path += f"_sample{sample}"

    # Add file extension
    output_path += ".json"

    return output_path


def contain_codes(visit, target_codes):
    """Check if visit contains any of the target codes"""
    if visit["visit_type"] == "cd":
        codes = [visit["acode_icd9_1"], visit["acode_icd9_2"], visit["acode_icd9_3"]]
    elif visit["visit_type"] == "dd":
        codes = []
        for k in ["icd9cm_code", "icd9cm_code_1", "icd9cm_code_2", "icd9cm_code_3", "icd9cm_code_4"]:
            if type(visit[k]) == list:
                codes += visit[k]
            else:
                codes.append(visit[k])
        codes = [code for code in set(codes) if code]
    else:
        return False

    for target in target_codes:
        if len(fnmatch.filter(codes, target)):
            return True

    return False


def create_pre_history_window(history, index, duration=31):
    """Create a history window before a specific index with given duration"""
    history_window = []
    end_h = history[index]
    end_date = end_h["visit_date"]

    history_window.append(end_h)

    for h in reversed(history[:index]):
        date = h["visit_date"]

        if pre_tk.day_difference(end_date, date) > duration:
            break

        history_window.append(h)

    return list(reversed(history_window))


def create_post_history_window(history, index, duration=31):
    """Create a history window after a specific index with given duration"""
    history_window = []

    if not index:
        return history_window

    start_h = history[index]
    start_date = start_h["visit_date"]

    for h in history[index + 1:]:
        date = h["visit_date"]

        if pre_tk.day_difference(start_date, date) > duration:
            break

        history_window.append(h)

    return history_window


def contain_disease(history, codes):
    """Check if any visit in history contains the disease codes"""
    flag = sum([1 if contain_codes(h, codes) else 0 for h in history])

    if flag:
        return True

    return False


def add_cancer_info_to_patients(patient, all_cancer_codes, target_cancer_list):
    cancer_index = []
    target_cancer_index = []
    new_patient = {k:v for k, v in patient.items()}
    history = patient["history"]

    for idx, visit in enumerate(history):
        if visit["visit_type"] == "gd":
            continue
        if contain_codes(visit, all_cancer_codes):
            cancer_index.append(idx)
        if contain_codes(visit, target_cancer_list):
            target_cancer_index.append(idx)

    new_patient["cancer_index"] = cancer_index
    new_patient["target_cancer_index"] = target_cancer_index
    new_patient["first_target_cancer"] = False

    if len(target_cancer_index):
        if target_cancer_index[0] == cancer_index[0]:
            new_patient["first_target_cancer"] = True

        first_target_cancer_index = min(target_cancer_index)
        target_cancer_first_visit = history[first_target_cancer_index]
        new_patient["first_target_cancer_index"] = first_target_cancer_index
        gender_at_cancer_time = target_cancer_first_visit["id_sex"]
        age_at_cancer_time = int(pre_tk.calculate_age(target_cancer_first_visit["id_birthday"], target_cancer_first_visit["visit_date"]))
        history_at_cancer_time = int(pre_tk.day_difference(history[0]["visit_date"], target_cancer_first_visit["visit_date"]) / 365.0)
        history_length = int(pre_tk.day_difference(history[0]["visit_date"], history[-1]["visit_date"]) / 365.0)
        new_patient["control_fetch_key"] = "%s-%d-%d-%d"%(gender_at_cancer_time, age_at_cancer_time, history_at_cancer_time, history_length)

    return new_patient


def map_control_patient(patient, control_fetch_key):
    """Map control patients based on control fetch keys"""
    end_idx = -1
    history = patient["history"]
    history_length = int(pre_tk.day_difference(history[0]["visit_date"], history[-1]["visit_date"]) / 365.0)

    for idx, visit in enumerate(history):
        if visit["visit_type"] == "gd":
            current_gender = visit["sex"]
        else:
            current_gender = visit["id_sex"]

        if not visit["id_birthday"]:
            continue

        current_age = int(pre_tk.calculate_age(visit["id_birthday"], visit["visit_date"]))
        current_length = int(pre_tk.day_difference(history[0]["visit_date"], visit["visit_date"]) / 365.0)
        current_control_key = "%s-%d-%d-%d"%(current_gender, current_age, current_length, history_length)
        if current_control_key in control_fetch_key:
            end_idx = idx
            break

    if end_idx > 0:
        return {
            "patient_id": patient["patient_id"],
            "history": history[:end_idx + 1]
        }

    return False


def history_cut_off(patient, cutoff_length=10):
    """Cut off patient history based on cutoff length"""
    end_idx = -1
    history = patient["history"]
    last_visit_date = history[-1]["visit_date"]

    for idx, visit in reversed(list(enumerate(history))):
        current_history_length = int(pre_tk.day_difference(visit["visit_date"], last_visit_date) / 365.0)
        current_age = int(pre_tk.calculate_age(visit["id_birthday"], visit["visit_date"]))
        if current_history_length > cutoff_length:
            end_idx = idx
            break

    if end_idx > 0:
        return {
            "patient_id": patient["patient_id"],
            "history": history[:end_idx + 1]
        }

    return False


def create_cancer_screening_task_dataset(patients, vocab=None, tokenizer=None, mapping=None, target_cancer=None,
                                        time_window_year=1, history_len_year=5, threshold=0, include_no_matching=False,
                                        cutoff_length=10, risk_only=None, tokenizer_type="default", pure_text=False, raw_output=False):
    """Create cancer screening task dataset using tokenized_task_create.py logic"""

    def create_cancer_task_sample(cancer_patient):
        task_dataset = []
        history = cancer_patient["history"]
        patient_id = cancer_patient["patient_id"]
        first_target_cancer_index = cancer_patient["first_target_cancer_index"]
        first_target_cancer = cancer_patient["first_target_cancer"]
        first_target_cancer_date = history[first_target_cancer_index]["visit_date"]
        one_year_before_history = [visit for visit in history[:first_target_cancer_index] if pre_tk.ordered_day_difference(visit["visit_date"], first_target_cancer_date, time_window_year * 365)]

        if len(one_year_before_history) < 3:
            return None
        # case_history = create_pre_history_window(one_year_before_history, len(one_year_before_history)-1, duration=history_len_year * 365)

        window_a = create_pre_history_window(one_year_before_history, len(one_year_before_history)-1, duration=history_len_year * 365)
        window_b = create_pre_history_window(one_year_before_history, len(one_year_before_history)-2, duration=history_len_year * 365)

        token_a = pre_tk.history_to_ids_sequence(window_a, vocab)
        token_b = pre_tk.history_to_ids_sequence(window_b, vocab)

        # Raw output mode - return case_history and label without tokenization
        if raw_output:
            task_dataset.append({
                "patient_id": patient_id,
                "case_history": case_history,
                "first_target": first_target_cancer,
                "label": 1
            })
            return task_dataset

        # Choose tokenization method based on tokenizer_type
        if tokenizer_type == "default":
            # tokenized_outputs = pre_tk.history_to_ids_sequence(case_history, vocab)

            task_dataset.append({
                "anchor_input_ids": token_a[0],
                "anchor_positions": token_a[1],

                "positive_input_ids": token_b[0],
                "positive_positions": token_b[1],

                "first_target":first_target_cancer,
                "label": 1,
                "patient_id": patient_id
            })


            # task_dataset.append({
            #     "patient_id": patient_id,
            #     "input_ids": tokenized_outputs[0],
            #     "positions": tokenized_outputs[1],
            #     "first_target":first_target_cancer,
            #     "label": 1
            # })
        elif tokenizer_type in ["qwen", "pythia"]:
            tokenized_outputs = pre_tk_qwen.history_to_temporal_sequence(case_history, tokenizer, mapping, pure_text=pure_text)
            # Qwen tokenizer only returns input_ids, so we use empty array for positions
            task_dataset.append({
                "patient_id": patient_id,
                "input_ids": tokenized_outputs,
                "positions": [],
                "first_target":first_target_cancer,
                "label": 1
            })
        elif tokenizer_type == "mix_text":
            tokenized_outputs_ids = pre_tk.history_to_ids_sequence(case_history, vocab)
            tokenized_outputs_text = pre_tk_qwen.history_to_temporal_sequence(case_history, tokenizer, mapping, pure_text=pure_text)
            task_dataset.append({
                "patient_id": patient_id,
                "input_ids": tokenized_outputs_ids[0],
                "positions": tokenized_outputs_ids[1],
                "input_text": tokenized_outputs_text,
                "first_target":first_target_cancer,
                "label": 1
            })
        else:  # biogpt
            tokenized_outputs = pre_tk_biogpt.history_to_temporal_sequence(case_history, tokenizer, mapping)
            # BioGPT tokenizer only returns input_ids, so we use empty array for positions
            task_dataset.append({
                "patient_id": patient_id,
                "input_ids": tokenized_outputs,
                "positions": [],
                "first_target":first_target_cancer,
                "label": 1
            })
        return task_dataset

    def create_non_cancer_task_sample(cancer_free_patient, add_match_flag=None):
        task_dataset = []
        history = cancer_free_patient["history"]
        patient_id = cancer_free_patient["patient_id"]
        target_control_index = len(history) - 1
        target_control_date = history[target_control_index]["visit_date"]
        one_year_before_history = [visit for visit in history[:target_control_index] if pre_tk.ordered_day_difference(visit["visit_date"], target_control_date, time_window_year * 365)]

        # if len(one_year_before_history) < 2:
        #     return task_dataset
        # case_history = create_pre_history_window(one_year_before_history, len(one_year_before_history)-1, duration=history_len_year * 365)

        if len(one_year_before_history) < 3:
            return None
        # case_history = create_pre_history_window(one_year_before_history, len(one_year_before_history)-1, duration=history_len_year * 365)

        window_a = create_pre_history_window(one_year_before_history, len(one_year_before_history)-1, duration=history_len_year * 365)
        window_b = create_pre_history_window(one_year_before_history, len(one_year_before_history)-2, duration=history_len_year * 365)

        token_a = pre_tk.history_to_ids_sequence(window_a, vocab)
        token_b = pre_tk.history_to_ids_sequence(window_b, vocab)


        # Raw output mode - return case_history and label without tokenization
        if raw_output:
            if add_match_flag != None:
                task_dataset.append({
                    "patient_id": patient_id,
                    "case_history": case_history,
                    "label": 0,
                    "matching": add_match_flag
                })
            else:
                task_dataset.append({
                    "patient_id": patient_id,
                    "case_history": case_history,
                    "label": 0
                })
            return task_dataset

        # Choose tokenization method based on tokenizer_type
        if tokenizer_type == "default":
            # tokenized_outputs = pre_tk.history_to_ids_sequence(case_history, vocab)
            if add_match_flag != None:
                task_dataset.append({
                    "patient_id": patient_id,
                    "input_ids": tokenized_outputs[0],
                    "positions": tokenized_outputs[1],
                    "label": 0,
                    "matching":add_match_flag
                })
            else:
                task_dataset.append({
                    "anchor_input_ids": token_a[0],
                    "anchor_positions": token_a[1],

                    "positive_input_ids": token_b[0],
                    "positive_positions": token_b[1],

                    "label": 0,
                    "patient_id": patient_id
                })

                # task_dataset.append({
                #     "patient_id": patient_id,
                #     "input_ids": tokenized_outputs[0],
                #     "positions": tokenized_outputs[1],
                #     "label": 0
                # })
        elif tokenizer_type in ["qwen", "pythia"]:
            tokenized_outputs = pre_tk_qwen.history_to_temporal_sequence(case_history, tokenizer, mapping, pure_text=pure_text)
            # Qwen tokenizer only returns input_ids, so we use empty array for positions
            if add_match_flag != None:
                task_dataset.append({
                    "patient_id": patient_id,
                    "input_ids": tokenized_outputs,
                    "positions": [],
                    "label": 0,
                    "matching":add_match_flag
                })
            else:
                task_dataset.append({
                    "patient_id": patient_id,
                    "input_ids": tokenized_outputs,
                    "positions": [],
                    "label": 0
                })
        elif tokenizer_type == "mix_text":
            tokenized_outputs_ids = pre_tk.history_to_ids_sequence(case_history, vocab)
            tokenized_outputs_text = pre_tk_qwen.history_to_temporal_sequence(case_history, tokenizer, mapping, pure_text=pure_text)
            task_dataset.append({
                "patient_id": patient_id,
                "input_ids": tokenized_outputs_ids[0],
                "positions": tokenized_outputs_ids[1],
                "input_text": tokenized_outputs_text,
                "label": 0
            })
        else:  # biogpt
            tokenized_outputs = pre_tk_biogpt.history_to_temporal_sequence(case_history, tokenizer, mapping)
            # BioGPT tokenizer only returns input_ids, so we use empty array for positions
            if add_match_flag != None:
                task_dataset.append({
                    "patient_id": patient_id,
                    "input_ids": tokenized_outputs,
                    "positions": [],
                    "label": 0,
                    "matching":add_match_flag
                })
            else:
                task_dataset.append({
                    "patient_id": patient_id,
                    "input_ids": tokenized_outputs,
                    "positions": [],
                    "label": 0
                })
        return task_dataset

    # Locate first cancer diagnosis and make sure no other cancer in previous visits
    patients_with_cancer_info = patients.map(lambda x:add_cancer_info_to_patients(x, cancer_code_table["all"], target_cancer))
    target_cancer_patients = patients_with_cancer_info.filter(lambda x:len(x["target_cancer_index"]) > threshold).cache()
    if risk_only == "low":
        target_cancer_patients = target_cancer_patients.filter(lambda x:x["first_target_cancer"] == True)
    if risk_only == "high":
        target_cancer_patients = target_cancer_patients.filter(lambda x:x["first_target_cancer"] == False)

    cancer_free_patients = patients_with_cancer_info.filter(lambda x:len(x["cancer_index"]) == 0).cache()
    control_fetch_keys = set(target_cancer_patients.map(lambda x:x["control_fetch_key"]).distinct().collect())
    control_cancer_patients = cancer_free_patients.map(lambda x:map_control_patient(x, control_fetch_keys)).filter(lambda x:x).cache()
    task_samples_with_cancer = target_cancer_patients.map(create_cancer_task_sample)

    if include_no_matching:
        control_cancer_patients_ids = control_cancer_patients.map(lambda x:x["patient_id"]).collect()
        cancer_free_patients_not_matched = cancer_free_patients.filter(lambda x:x["patient_id"] not in control_cancer_patients_ids).map(lambda x:history_cut_off(x, cutoff_length)).filter(lambda x:x)
        task_samples_without_cancer_no_match = cancer_free_patients_not_matched.map(lambda x:create_non_cancer_task_sample(x, add_match_flag=False))
        task_samples_without_cancer_match = control_cancer_patients.map(lambda x:create_non_cancer_task_sample(x, add_match_flag=True))
        task_samples_without_cancer = task_samples_without_cancer_match.union(task_samples_without_cancer_no_match)
    else:
        task_samples_without_cancer = control_cancer_patients.map(create_non_cancer_task_sample)
    task_samples = task_samples_with_cancer.union(task_samples_without_cancer)

    return task_samples


if __name__ == "__main__":
    args = parse_arguments()

    # Parse comma-separated inputs
    cancer_types = [ct.strip() for ct in args.cancer_types.split(',')]
    time_window_years = [int(year.strip()) for year in args.time_window_years.split(',')]
    risk_levels = [risk.strip() for risk in args.risk_only.split(',')]

    pure_text = args.pure_text.lower() == 'true'

    # Validate cancer types
    valid_cancer_types = ['pancreatic', 'liver', 'lung', 'all']
    for cancer_type in cancer_types:
        if cancer_type not in valid_cancer_types:
            raise ValueError(f"Invalid cancer type: {cancer_type}. Valid options: {valid_cancer_types}")

    # Validate risk levels
    valid_risk_levels = ['low', 'high', 'none']
    for risk_level in risk_levels:
        if risk_level not in valid_risk_levels:
            raise ValueError(f"Invalid risk level: {risk_level}. Valid options: {valid_risk_levels}")

    print(f"Starting cancer screening task creation with the following parameters:")
    print(f"  Tokenizer type: {args.tokenizer_type}")
    print(f"  Cancer types: {cancer_types}")
    print(f"  Time window years: {time_window_years}")
    print(f"  Risk levels: {risk_levels}")
    print(f"  History length (years): {args.history_len_year}")
    print(f"  Threshold: {args.threshold}")
    print(f"  Include no matching: {args.include_no_matching}")
    print(f"  Cutoff length (years): {args.cutoff_length}")
    print(f"  Pure text output: {pure_text}")
    print(f"  Output mode: {'Raw (no tokenization)' if args.raw_output else 'Tokenized'}")
    if args.sample:
        print(f"  Sample size: {args.sample} data points per task")
    if args.output_single_patient:
        print(f"  Output mode: Single patient files (local directory)")
    if args.filter_cancer != 'default':
        filter_str = "Has cancer only" if args.filter_cancer == 'has_cancer' else "No cancer only"
        print(f"  Cancer filter: {filter_str}")

    # Initialize Spark
    spark = SparkSession.builder.appName("Cancer Screening Task Creation").getOrCreate()
    sc = spark.sparkContext

    # Load mappings and tokenizer based on tokenizer type
    if args.tokenizer_type == "default":
        # Load vocabulary for default tokenizer
        vocab = json.load(open(args.vocab_path))
        tokenizer = None
        mapping = None
    elif args.tokenizer_type in ["qwen", "pythia", "mix_text"]:
        if args.tokenizer_type in ["qwen", "mix_text"]:
            # Load Qwen tokenizer and mappings
            from transformers import Qwen2Tokenizer
            tokenizer = Qwen2Tokenizer.from_pretrained("Qwen/Qwen-tokenizer")
        else:  # Pythia
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained("EleutherAI/gpt-neox-20b")
        drug_mapping = json.load(open(args.drug_mapping_path))
        icd_diag_mapping = json.load(open(args.icd_diag_mapping_path))
        icd_op_mapping = json.load(open(args.icd_op_mapping_path))
        mapping = (drug_mapping, icd_diag_mapping, icd_op_mapping)
        vocab = None
        if args.tokenizer_type == "mix_text":
            vocab = json.load(open(args.vocab_path))

    else:  # biogpt
        # Load BioGPT tokenizer and mappings
        from transformers import BioGptTokenizer
        tokenizer = BioGptTokenizer.from_pretrained("microsoft/biogpt")

        drug_mapping = json.load(open(args.drug_mapping_path))
        icd_diag_mapping = json.load(open(args.icd_diag_mapping_path))
        icd_op_mapping = json.load(open(args.icd_op_mapping_path))
        mapping = (drug_mapping, icd_diag_mapping, icd_op_mapping)
        vocab = None

    # Load patient data once
    patients = sc.textFile(args.input_path).map(json.loads).cache()

    # Counter for total datasets created
    total_datasets_created = 0

    # Iterate through all combinations of cancer types, time windows, and risk levels
    for cancer_type in cancer_types:
        for time_window_year in time_window_years:
            for risk_level in risk_levels:
                print(f"\n{'='*60}")
                print(f"Processing: {cancer_type} cancer with {time_window_year}-year time window, risk level: {risk_level}")
                print(f"{'='*60}")

                # Get target cancer codes
                target_cancer_codes = cancer_code_table[cancer_type]
                print(f"Target cancer codes: {target_cancer_codes}")

                # Convert risk_level to None if it's "none"
                risk_param = None if risk_level == "none" else risk_level

                # Generate output path
                output_path = generate_output_path(args.tokenizer_type, cancer_type, time_window_year, risk_param, pure_text,
                                                  raw_output=args.raw_output, sample=args.sample, filter_cancer=args.filter_cancer,
                                                  output_base_path=args.output_base_path)

                # Extract folder name for local output if needed
                if args.output_single_patient:
                    folder_name = os.path.basename(output_path)
                    if folder_name.endswith('.json'):
                        folder_name = folder_name[:-5]  # Remove .json extension
                    print(f"Output path (local): ./{folder_name}/")
                else:
                    print(f"Output path (S3): {output_path}")

                # Create cancer screening dataset
                print("Creating cancer screening dataset...")
                cancer_screening_dataset = create_cancer_screening_task_dataset(
                    patients=patients,
                    vocab=vocab,
                    tokenizer=tokenizer,
                    mapping=mapping,
                    target_cancer=target_cancer_codes,
                    time_window_year=time_window_year,
                    history_len_year=args.history_len_year,
                    threshold=args.threshold,
                    include_no_matching=args.include_no_matching,
                    cutoff_length=args.cutoff_length,
                    risk_only=risk_param,
                    tokenizer_type=args.tokenizer_type,
                    pure_text=pure_text,
                    raw_output=args.raw_output
                )

                # Flatten and convert to JSON
                output_dataset = cancer_screening_dataset.filter(lambda x: x is not None)
                output_dataset = output_dataset.flatMap(lambda x: x)
                # output_dataset = cancer_screening_dataset.flatMap(lambda x: x)

                # Filter by cancer status if specified
                if args.filter_cancer == 'has_cancer':
                    output_dataset = output_dataset.filter(lambda x: x.get("label", 0) == 1)
                    print(f"Filtering: Only output patients with cancer (label=1)")
                elif args.filter_cancer == 'no_cancer':
                    output_dataset = output_dataset.filter(lambda x: x.get("label", 0) == 0)
                    print(f"Filtering: Only output patients without cancer (label=0)")
                # else: default - no filtering

                # Sample if specified
                if args.sample:
                    output_dataset = sc.parallelize(output_dataset.take(args.sample))

                # Output single patient mode
                if args.output_single_patient:
                    # Use the folder name already extracted above
                    # Create local directory
                    os.makedirs(folder_name, exist_ok=True)
                    print(f"Created local directory: {folder_name}")

                    # Collect all data to local
                    print("Collecting data to local...")
                    all_samples = output_dataset.collect()
                    print(f"Collected {len(all_samples)} samples")

                    # Save each patient as a separate JSON file
                    for sample in all_samples:
                        # sample is already a dict from flatMap
                        patient_id = sample.get("patient_id", "unknown")
                        file_path = os.path.join(folder_name, f"{patient_id}.json")

                        with open(file_path, 'w', encoding='utf-8') as f:
                            json.dump(sample, f, ensure_ascii=False, indent=2)

                    print(f"Saved {len(all_samples)} patient files to {folder_name}/")
                    total_datasets_created += 1
                else:
                    # Standard output mode - save to S3
                    output_dataset = output_dataset.map(json.dumps)
                    output_dataset.saveAsTextFile(output_path, compressionCodecClass="org.apache.hadoop.io.compress.GzipCodec")
                    print(f"Saving dataset to {output_path}")
                    total_datasets_created += 1

    print(f"\n{'='*60}")
    print(f"All cancer screening task creation completed successfully!")
    print(f"Total datasets created: {total_datasets_created}")
    print(f"{'='*60}")

    spark.stop()
