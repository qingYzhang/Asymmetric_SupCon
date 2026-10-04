#!/usr/bin/env python3
"""
NHIRD Task Dataset Creation Tool

This script creates various task datasets from NHIRD patient data.
It uses code-based tokenization (pretokenize_code).

Usage:
    spark-submit nhird_task_create.py --task_type disease_screening --disease_types diabetes,hypertension --time_window_years 1 [options]
    spark-submit nhird_task_create.py --task_type readmission --use_icu --time_window 30 [options]
    spark-submit nhird_task_create.py --task_type mortality --use_icu [options]

Arguments:
    --task_type: Type of task - "disease_screening", "readmission", "mortality", "length_of_stay", "long_length_of_stay", "icu_transfer" (required)
    --disease_types: Types of disease for disease_screening task (comma-separated, e.g., "diabetes,hypertension")
    --time_window_years: Years before disease diagnosis for disease_screening (comma-separated, e.g., "1,2,3")
    --time_window: Days for readmission task (default: 30)
    --post_discharge: Use post-discharge mode for disease_screening (EHRSHOT style: predict disease after discharge)
    --use_icu: Filter by ICU stays for readmission/mortality/length_of_stay/long_length_of_stay tasks (default: None, meaning all admissions)
    --history_len_year: Years of history to include (default: 5)
    --threshold: Minimum number of disease occurrences (default: 0)
    --drug_mapping_path: Path to drug mapping table (default: drug_mapping_table.json)
    --vocab_path: Path to vocabulary file (default: vocabulary.json)
    --output_base_path: Base path for output datasets (default: s3a://dataset/nhird_tasks/)
    --raw_output: Output raw case_history and label without tokenization (default: False)
    --sample: Sample n data points per task (default: None, output all data)

Example Usage:

        # Disease screening - disease risk prediction (default mode)
        spark-submit nhird_task_create.py \
            --task_type disease_screening \
            --disease_types diabetes,hypertension,hyperlipidemia \
            --time_window_years 1,3,5

        # Disease screening - post-discharge prediction (EHRSHOT style)
        spark-submit nhird_task_create.py \
            --task_type disease_screening \
            --disease_types hypertension,hyperlipidemia,celiac,lupus,heart_attack \
            --time_window_years 1 \
            --post_discharge

        # 30-day readmission prediction - all admissions
        spark-submit nhird_task_create.py \
            --task_type readmission \
            --time_window 30

        # Long length of stay prediction - all admissions
        spark-submit nhird_task_create.py \
            --task_type long_length_of_stay

        # ICU transfer prediction
        spark-submit nhird_task_create.py \
            --task_type icu_transfer

        # Raw output mode (without tokenization)
        spark-submit nhird_task_create.py \
            --task_type readmission \
            --time_window 30 \
            --raw_output

        # Sample mode (output only 100 data points)
        spark-submit nhird_task_create.py \
            --task_type readmission \
            --time_window 30 \
            --sample 100

"""

import json
import sys
import argparse
from pyspark.sql import SparkSession
import datetime
import fnmatch
import re
import pickle
import pretokenize_code as pre_tk


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Create NHIRD task dataset')

    # Required arguments
    parser.add_argument('--task_type', type=str, required=True,
                       choices=['disease_screening', 'readmission', 'mortality', 'length_of_stay',
                               'long_length_of_stay', 'icu_transfer', 'drug_recommendation',
                               'drug_effectiveness', 'treatment_plan_effectiveness'],
                       help='Type of task to create')

    # Task-specific arguments
    parser.add_argument('--disease_types', type=str, default='',
                       help='Types of disease (comma-separated, e.g., "diabetes,hypertension")')
    parser.add_argument('--time_window_years', type=str, default='1',
                       help='Years before disease diagnosis (comma-separated, e.g., "1,2,3")')
    parser.add_argument('--time_window', type=int, default=30,
                       help='Days for readmission or drug_effectiveness tasks')
    parser.add_argument('--post_discharge', action='store_true',
                       help='Use post-discharge mode for disease_screening (EHRSHOT style)')
    parser.add_argument('--use_icu', action='store_true',
                       help='Filter by ICU stays for readmission/mortality/length_of_stay/long_length_of_stay tasks')
    parser.add_argument('--history_len_year', type=int, default=5,
                       help='Years of history to include')
    parser.add_argument('--threshold', type=int, default=0,
                       help='Minimum number of disease occurrences')

    # File paths
    parser.add_argument('--drug_mapping_path', type=str, default='/data/user_data/stevenz3/Domain-Adaptation-EHRSHOT-Benchmark/drug_mapping_table.json',
                       help='Path to drug mapping table')
    parser.add_argument('--vocab_path', type=str, default='/data/user_data/stevenz3/Domain-Adaptation-EHRSHOT-Benchmark/vocabulary.json',
                       help='Path to vocabulary file')
    parser.add_argument('--output_base_path', type=str, default='s3a://dataset/nhird_tasks/',
                       help='Base path for output datasets (default: s3a://dataset/nhird_tasks/)')
    parser.add_argument('--input_path', type=str, required=True,
                       help='Path to input patient data (e.g., s3a://dataset/nhird_new/finetuned_patients_v1.json)')

    # Output format
    parser.add_argument('--raw_output', action='store_true',
                       help='Output raw case_history and label without tokenization')
    parser.add_argument('--sample', type=int, default=None,
                       help='Sample n data points per task (default: None, output all data)')

    return parser.parse_args()


disease_code_table = {
    "aom": ["381*"],
    "ut": ["599*"],
    "ac": ["595*"],
    "bp": ["481*", "482*", "483*"],
    "stroke": ["43301", "43311", "43321", "43331", "43381", "43391", "43401", "43411", "43491"],
    "heart_attack": ["410*"],  # Acute MI
    "hypertension": ["401*"],
    "hyperlipidemia": ["272*"],
    "diabetes": ["250*"],
    "celiac": ["5790"],
    "lupus": ["7100"]
}

chronic_bad_outcome_table = {
    "hypertension": ["402*", "403*", "404*", "434*", "410*", "437*"],
    "hyperlipidemia": ["410*", "411*", "412*", "413*", "414*", "428*", "429*", "43*",],
    "diabetes": ["361*", "362*", "365*", "366*", "369*"]
}


def generate_output_path(base_path, task_type, disease_type=None, time_window_year=None, time_window=None, use_icu=None, post_discharge=False, raw_output=False, sample=None):
    """Generate output path based on task type and parameters"""
    # Remove trailing slash if present
    base_path = base_path.rstrip('/')

    # Task-specific path construction
    if task_type == "disease_screening":
        if disease_type and time_window_year:
            mode_suffix = "_post_discharge" if post_discharge else ""
            output_path = f"{base_path}/disease_screening{mode_suffix}_dataset_{disease_type}_{time_window_year}y"
        else:
            raise ValueError("disease_type and time_window_year are required for disease_screening task")
    elif task_type == "readmission":
        icu_suffix = "_icu" if use_icu else "_all"
        output_path = f"{base_path}/readmission_dataset{icu_suffix}_{time_window}d"
    elif task_type == "mortality":
        icu_suffix = "_icu" if use_icu else "_all"
        output_path = f"{base_path}/mortality_dataset{icu_suffix}"
    elif task_type == "length_of_stay":
        icu_suffix = "_icu" if use_icu else "_all"
        output_path = f"{base_path}/length_of_stay_dataset{icu_suffix}"
    elif task_type == "long_length_of_stay":
        icu_suffix = "_icu" if use_icu else "_all"
        output_path = f"{base_path}/long_length_of_stay_dataset{icu_suffix}"
    elif task_type == "icu_transfer":
        output_path = f"{base_path}/icu_transfer_dataset"
    elif task_type == "drug_recommendation":
        output_path = f"{base_path}/drug_recommendation_dataset"
    elif task_type == "drug_effectiveness":
        if disease_type:
            output_path = f"{base_path}/drug_effectiveness_dataset_{disease_type}"
        else:
            raise ValueError("disease_type is required for drug_effectiveness task")
    elif task_type == "treatment_plan_effectiveness":
        if disease_type:
            output_path = f"{base_path}/treatment_plan_effectiveness_dataset_{disease_type}"
        else:
            raise ValueError("disease_type is required for treatment_plan_effectiveness task")
    else:
        raise ValueError(f"Unknown task type: {task_type}")

    # Add suffix for raw_output mode
    if raw_output:
        output_path += "_raw"

    # Add suffix for sample mode
    if sample:
        output_path += f"_sample{sample}"

    # Add file extension
    output_path += ".json"

    return output_path


def contain_codes(visit, target_codes):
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
    flag = sum([1 if contain_codes(h, codes) else 0 for h in history])

    if flag:
        return True

    return False

def to_valid_dd(x):
    new_x = {}
    valid_keys = ['fee_ym', 'appl_type', 'hosp_id', 'appl_date', 'case_type', 'seq_no', 'id', 'id_birthday', 'gave_kind', 'trac_even', 'card_seq_no', 'func_type', 'in_date', 'out_date', 'appl_beg_date', 'appl_end_date', 'e_bed_day', 's_bed_day', 'prsn_id', 'drg_code', 'ext_code_1', 'ext_code_2', 'tran_code', 'icd9cm_code', 'icd9cm_code_1', 'icd9cm_code_2', 'icd9cm_code_3', 'icd9cm_code_4', 'icd_op_code', 'icd_op_code_1', 'icd_op_code_2', 'icd_op_code_3', 'icd_op_code_4', 'diag_amt', 'room_amt', 'meal_amt', 'amin_amt', 'rado_amt', 'thrp_amt', 'sgry_amt', 'phsc_amt', 'blod_amt', 'hd_amt', 'ane_amt', 'metr_amt', 'drug_amt', 'dscv_amt', 'nrtp_amt', 'injt_amt', 'baby_amt', 'charg_amt', 'med_amt', 'part_amt', 'appl_amt', 'eb_appl30_amt', 'eb_part30_amt', 'eb_appl60_amt', 'eb_part60_amt', 'eb_appl61_amt', 'eb_part61_amt', 'sb_appl30_amt', 'sb_part30_amt', 'sb_appl90_amt', 'sb_part90_amt', 'sb_appl180_amt', 'sb_part180_amt', 'sb_appl181_amt', 'sb_part181_amt', 'part_mark', 'id_sex', 'order_info', 'visit_date', 'visit_type']
    for k, v in x.items():
        if k in valid_keys:
            new_x[k] = v
    return new_x

def merge_dd_visits(same_in_date_visits, idx_list):
    new_idx = min(idx_list) # Should be the first index as the list is in reverse order. Just in case to use min.
    in_date = min([dd["in_date"] for dd in same_in_date_visits])
    out_date = max([dd["out_date"] for dd in same_in_date_visits])
    tran_codes = [dd["tran_code"] for dd in same_in_date_visits if dd["tran_code"] != "2"]
    visit_type = "dd"
    merged_dd_visit = {key:[] for key in same_in_date_visits[0].keys()}
    merged_dd_visit["in_date"] = in_date
    merged_dd_visit["out_date"] = out_date
    merged_dd_visit["tran_code"] = tran_codes
    merged_dd_visit["visit_type"] = visit_type
    merged_dd_visit["visit_date"] = in_date

    for dd in same_in_date_visits:
        merged_dd_visit["order_info"] += dd["order_info"]
        if type(dd["icd_op_code"]) == list:
            merged_dd_visit["icd_op_code"] += dd["icd_op_code"]
        else:
            merged_dd_visit["icd_op_code"].append(dd["icd_op_code"])

        for k in merged_dd_visit.keys():
            if k not in ["in_date", "out_date", "tran_code", "visit_type", "visit_date", "order_info", "icd_op_code"]:
                merged_dd_visit[k].append(dd[k])

    for k, v in merged_dd_visit.items():
        if k not in ["in_date", "out_date", "tran_code", "visit_type", "visit_date", "order_info", "icd_op_code"]:
            v = list(set(v))
            if len(v) == 1:
                v = v[0]
            else:
                try:
                    v = sum(v)
                except:
                    pass
        merged_dd_visit[k] = v

    if len(merged_dd_visit["id_birthday"]) > 1:
        merged_dd_visit["id_birthday"] = merged_dd_visit["id_birthday"][0]

    return new_idx, merged_dd_visit

def group_long_stay(patient, id_out_table):
    patient_id = patient["patient_id"]
    history = patient["history"]
    dd_visits_dict = {idx:to_valid_dd(visit) for idx, visit in enumerate(history) if visit["visit_type"] == "dd"}
    visit_by_in_date = {}
    new_dd_visits_dict = {}
    new_history = []

    for idx, visit in dd_visits_dict.items():
        in_date = visit["in_date"]
        if in_date not in visit_by_in_date:
            visit_by_in_date[in_date] = []
        visit_by_in_date[in_date].append(idx)

    for date, idx_list in visit_by_in_date.items():
        if len(idx_list) > 1:
            same_in_date_visits = [dd_visits_dict[idx] for idx in idx_list]
            new_idx, merged_dd_visit = merge_dd_visits(same_in_date_visits, idx_list)

            for idx in idx_list:
                if idx == new_idx:
                    new_dd_visits_dict[idx] = merged_dd_visit
                else:
                    new_dd_visits_dict[idx] = None
        else:
            idx = idx_list[0]
            new_dd_visits_dict[idx] = dd_visits_dict[idx]

    for idx, visit in enumerate(history):
        if visit["visit_type"] != "dd":
            new_history.append(visit)
        else:
            if new_dd_visits_dict[idx]:
                dd_visit = new_dd_visits_dict[idx]
                dd_visit["icu_stay"] = check_icu_stay(dd_visit)
                dd_visit["mortality_mark"] = check_mortality(dd_visit, id_out_table)
                new_history.append(dd_visit)

    new_patient = {
        "patient_id": patient_id,
        "history": new_history
    }

    return new_patient

def check_mortality(dd, id_out_table):
    def _check_mortality(patient_id, code):
        if code in set(["4", "A", "9"]):
            return True
        if code == "5" and patient_id in id_out_table and id_out_table[patient_id] != "":
            return True
        return False

    patient_id = dd["id"]
    tran_code = dd["tran_code"]

    if type(tran_code) == list:
        for code in tran_code:
            if _check_mortality(patient_id, code):
                return True
    else:
        if _check_mortality(patient_id, tran_code):
            return True

    return False

def check_icu_stay(dd):
    icd_stay_code = set(["03010E", "03011F", "03012G", "03104E", "03105F", "03106G", "03047E", "03048F", "03049G"])

    for order in dd["order_info"]:
        if order["order_code"] in icd_stay_code:
            return True

    return False

def add_icu_stay_mortality_flag(patient, id_out_table):
    patient_id = patient["patient_id"]
    history = patient["history"]
    new_history = []

    for visit in history:
        if visit["visit_type"] == "dd":
            visit["icu_stay"] = check_icu_stay(visit)
            visit["mortality_mark"] = check_mortality(visit, id_out_table)
        new_history.append(visit)

    new_patient = {
        "patient_id": patient_id,
        "history": new_history
    }

    return new_patient

def categorize_los(days):
    if days < 1:
        return 0
    elif 1 <= days <= 7:
        return days
    elif 7 < days <= 14:
        return 8
    else:
        return 9

def categorize_len(length):
    time_range = range(0, 130, 1)
    for i in range(len(time_range) - 1):
        if time_range[i] <= length < time_range[i+1]:
            return time_range[i+1]
    return time_range[-1]

def add_disease_info_to_patients(patient, target_disease_list):
    target_disease_index = []
    new_patient = {k:v for k, v in patient.items()}
    history = patient["history"]

    for idx, visit in enumerate(history):
        if visit["visit_type"] == "gd":
            continue
        if contain_codes(visit, target_disease_list):
            target_disease_index.append(idx)

    new_patient["target_disease_index"] = target_disease_index

    if len(target_disease_index):
        first_target_disease_index = min(target_disease_index)
        target_disease_first_visit = history[first_target_disease_index]
        new_patient["first_target_disease_index"] = first_target_disease_index
        gender_at_disease_time = target_disease_first_visit["id_sex"]
        age_at_disease_time = int(pre_tk.calculate_age(target_disease_first_visit["id_birthday"], target_disease_first_visit["visit_date"]))
        history_at_disease_time = int(pre_tk.day_difference(history[0]["visit_date"], target_disease_first_visit["visit_date"]) / 365.0)
        history_length = int(pre_tk.day_difference(history[0]["visit_date"], history[-1]["visit_date"]) / 365.0)
        new_patient["control_fetch_key"] = "%s-%d-%d-%d"%(gender_at_disease_time, age_at_disease_time, history_at_disease_time, history_length)

    return new_patient

def map_control_patient(patient, control_fetch_key):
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

def return_valid_drugs(cd, drug_mapping_table):
    valid_drugs = []
    drug_codes = [order["drug_no"] for order in cd["order_info"] if len(order["drug_no"]) == 10]

    for drug in drug_codes:
        if drug in drug_mapping_table and drug_mapping_table[drug] != "":
            if "ingredients" in drug_mapping_table[drug] and len(drug_mapping_table[drug]["ingredients"]):
                valid_drugs.append(drug)

    return valid_drugs

def valid_cd(cd, drug_mapping_table):
    icd_diagnosis_codes = [code for code in [cd["acode_icd9_1"], cd["acode_icd9_2"], cd["acode_icd9_3"]] if code]
    valid_drugs = return_valid_drugs(cd, drug_mapping_table)

    if len(icd_diagnosis_codes) * len(valid_drugs) != 0:
        return True

    return False

def valid_dd(dd):
    icd_diagnosis_codes = [
        dd["icd9cm_code"], dd["icd9cm_code_1"], dd["icd9cm_code_2"], dd["icd9cm_code_3"],
        dd["icd9cm_code_4"]]
    icd_procedure_codes = [ dd["icd_op_code"], dd["icd_op_code_1"], dd["icd_op_code_2"],
        dd["icd_op_code_3"], dd["icd_op_code_4"]
    ]
    icd_diagnosis_codes = pre_tk.standardize_codes(icd_diagnosis_codes)
    icd_procedure_codes = pre_tk.standardize_codes(icd_procedure_codes)
    order_codes = [order["order_code"] for order in dd["order_info"]]

    if len(icd_diagnosis_codes) * len(icd_procedure_codes) != 0:
        return True
    if len(icd_diagnosis_codes) * len(order_codes) != 0:
        return True

    return False

def validate_history(patient):
    validated_patient = {k:v for k, v in patient.items()}
    validated_history = []

    for i, visit in enumerate(patient["history"]):
        if visit["visit_date"] == "":
            continue
        validated_history.append(visit)

    validated_history = sorted(validated_history, key=lambda x:x["visit_date"])
    validated_patient["history"] = validated_history

    return validated_patient

def create_readmission_task_dataset(patient, vocab, use_icu=None, time_window=30, history_len_year=5, raw_output=False):
    task_dataset = []
    history = patient["history"]

    if use_icu == None:
        dd_visits = [(idx, visit) for idx, visit in enumerate(history) if visit["visit_type"] == "dd"]

    else:
        dd_visits = [(idx, visit) for idx, visit in enumerate(history) if visit["visit_type"] == "dd" and visit["icu_stay"] == use_icu]

    if len(dd_visits) < 2:
        return task_dataset

    for i in range(len(dd_visits)-1):
        idx, visit = dd_visits[i]
        if not valid_dd(visit):
            continue
        next_idx, next_visit = dd_visits[i+1]
        time_diff = pre_tk.day_difference(visit["visit_date"], next_visit["visit_date"])

        # Exclude same-day readmission
        if time_diff == 0:
            continue

        label = 1 if time_diff <= time_window else 0
        history_days = history_len_year * 365
        case_history = create_pre_history_window(history, idx, duration=history_days)

        if raw_output:
            task_dataset.append({
                "case_history": case_history,
                "label": label
            })
        else:
            tokenized_outputs = pre_tk.history_to_ids_sequence(case_history, vocab)
            task_dataset.append({
                "input_ids": tokenized_outputs[0],
                "positions": tokenized_outputs[1],
                "label": label
            })

    return task_dataset

def create_mortality_prediction_task_dataset(patient, vocab, use_icu=True, history_len_year=5, raw_output=False):
    task_dataset = []
    history = patient["history"]
    dd_visits = [(idx, visit) for idx, visit in enumerate(history) if visit["visit_type"] == "dd" and visit["icu_stay"] == use_icu]

    if len(dd_visits) < 2:
        return task_dataset

    for i in range(len(dd_visits)-1):
        idx, visit = dd_visits[i]
        if not valid_dd(visit):
            continue
        label = 0

        for j in range(1, len(dd_visits)):
            if i+j > len(dd_visits)-1:
                break

            future_idx, future_visit = dd_visits[i+j]
            time_diff = pre_tk.day_difference(visit["visit_date"], future_visit["visit_date"])
            if future_visit["mortality_mark"] and j == 1:
                if future_visit["mortality_mark"] and time_diff <= 90:
                    label = 1
                break

        history_days = history_len_year * 365
        case_history = create_pre_history_window(history, idx, duration=history_days)

        if raw_output:
            task_dataset.append({
                "case_history": case_history,
                "label": label,
            })
        else:
            tokenized_outputs = pre_tk.history_to_ids_sequence(case_history, vocab)
            task_dataset.append({
                "input_ids": tokenized_outputs[0],
                "positions": tokenized_outputs[1],
                "label": label,
            })

    return task_dataset

def create_length_of_stay_task_dataset(patient, vocab, use_icu=True, history_len_year=5, raw_output=False):
    task_dataset = []
    history = patient["history"]
    dd_visits = [(idx, visit) for idx, visit in enumerate(history) if visit["visit_type"] == "dd" and visit["icu_stay"] == use_icu]

    for idx, visit in dd_visits:
        if not valid_dd(visit):
            continue
        try:
            los_days = pre_tk.day_difference(visit["in_date"], visit["out_date"])
        except:
            los_days = visit["e_bed_day"] + visit["s_bed_day"]

        los_category = categorize_los(los_days)
        history_days = history_len_year * 365
        case_history = create_pre_history_window(history, idx, duration=history_days)

        if raw_output:
            task_dataset.append({
                "case_history": case_history,
                "label": los_category
            })
        else:
            tokenized_outputs = pre_tk.history_to_ids_sequence(case_history, vocab)
            task_dataset.append({
                "input_ids": tokenized_outputs[0],
                "positions": tokenized_outputs[1],
                "label": los_category
            })

    return task_dataset

def create_long_length_of_stay_task_dataset(patient, vocab, use_icu=True, history_len_year=5, raw_output=False):
    """
    Create long length of stay prediction task dataset.
    Binary classification:
    - Label 1: LOS >= 7 days (Positive)
    - Label 0: 1 <= LOS < 7 days (Negative)
    - Exclude: Same-day discharge (LOS < 1 day)
    """
    task_dataset = []
    history = patient["history"]
    dd_visits = [(idx, visit) for idx, visit in enumerate(history) if visit["visit_type"] == "dd" and visit["icu_stay"] == use_icu]

    for idx, visit in dd_visits:
        if not valid_dd(visit):
            continue
        try:
            los_days = pre_tk.day_difference(visit["in_date"], visit["out_date"])
        except:
            los_days = visit["e_bed_day"] + visit["s_bed_day"]

        # Exclude same-day discharge
        if los_days < 1:
            continue

        # Binary label: 1 if LOS >= 7 days, 0 if 1 <= LOS < 7 days
        label = 1 if los_days >= 7 else 0

        history_days = history_len_year * 365
        case_history = create_pre_history_window(history, idx, duration=history_days)

        if raw_output:
            task_dataset.append({
                "case_history": case_history,
                "label": label
            })
        else:
            tokenized_outputs = pre_tk.history_to_ids_sequence(case_history, vocab)
            task_dataset.append({
                "input_ids": tokenized_outputs[0],
                "positions": tokenized_outputs[1],
                "label": label
            })

    return task_dataset

def create_icu_transfer_task_dataset(patient, vocab, history_len_year=5, raw_output=False):
    """
    Create ICU transfer prediction task dataset.

    Prediction Point: 住院當日 23:59 (Admission day at 23:59)
    Observation Window: 該次住院期間 (During the hospitalization)
    Label:
        - 1 (Positive): Transferred to ICU during hospitalization
        - 0 (Negative): No ICU transfer during hospitalization
    Exclusion: Same-day ICU transfer (住院當天轉入 ICU 者排除)

    Args:
        patient: Patient data with history
        vocab: Vocabulary for tokenization
        history_len_year: Years of history to include (default: 5)
        raw_output: If True, output raw case_history instead of tokenized data

    Returns:
        List of task samples with input_ids, positions, and binary label
    """
    task_dataset = []
    history = patient["history"]

    # Get all hospitalization visits
    dd_visits = [(idx, visit) for idx, visit in enumerate(history) if visit["visit_type"] == "dd"]

    for idx, visit in dd_visits:
        if not valid_dd(visit):
            continue

        # Calculate length of stay
        try:
            los_days = pre_tk.day_difference(visit["in_date"], visit["out_date"])
        except:
            los_days = visit["e_bed_day"] + visit["s_bed_day"]

        # Exclude same-day ICU transfer (住院當天轉入 ICU 者排除)
        # If LOS < 1 day and has ICU stay, it means same-day transfer
        if los_days < 1 and visit["icu_stay"]:
            continue

        # Binary label: 1 if transferred to ICU during hospitalization, 0 otherwise
        label = 1 if visit["icu_stay"] else 0

        # Use history up to admission day (住院當日 23:59)
        history_days = history_len_year * 365
        case_history = create_pre_history_window(history, idx, duration=history_days)

        if raw_output:
            task_dataset.append({
                "case_history": case_history,
                "label": label
            })
        else:
            tokenized_outputs = pre_tk.history_to_ids_sequence(case_history, vocab)
            task_dataset.append({
                "input_ids": tokenized_outputs[0],
                "positions": tokenized_outputs[1],
                "label": label
            })

    return task_dataset

def create_drug_recommendation_task_dataset(patient, vocab, drug_mapping_table, history_len_year=5, raw_output=False):
    task_dataset = []
    history = patient["history"]
    cd_visits = [(idx, visit) for idx, visit in enumerate(history) if visit["visit_type"] == "cd"]

    if len(cd_visits) < 2:
        return task_dataset

    for idx, visit in cd_visits:
        if not valid_cd(visit, drug_mapping_table):
            continue

        target_drugs = return_valid_drugs(visit, drug_mapping_table)
        history_days = history_len_year * 365
        case_history = create_pre_history_window(history, idx, duration=history_days)
        case_history[-1]["order_info"] = []

        if raw_output:
            task_dataset.append({
                "case_history": case_history,
                "label": target_drugs
            })
        else:
            target_drug_ids = [vocab["code2idx"][code] for code in target_drugs]
            tokenized_outputs = pre_tk.history_to_ids_sequence(case_history, vocab)
            task_dataset.append({
                "input_ids": tokenized_outputs[0],
                "positions": tokenized_outputs[1],
                "label": target_drug_ids
            })

    return task_dataset

def create_drug_effectiveness_prediction_task_dataset(patient, vocab, drug_mapping_table, disease_list, bad_outcome_list, time_window=31, history_days=62, raw_output=False):
    task_dataset = []
    history = patient["history"]
    target_cd_visits = [(idx, visit) for idx, visit in enumerate(history) if visit["visit_type"] == "cd" and contain_codes(visit, disease_list)]

    if len(target_cd_visits) < 2:
        return task_dataset

    for idx, visit in target_cd_visits:
        if not valid_cd(visit, drug_mapping_table):
            continue

        future_visits = create_post_history_window(history, idx, duration=time_window)
        label = 1 if contain_disease(future_visits, bad_outcome_list) else 0
        case_history = create_pre_history_window(history, idx, duration=history_days)

        if raw_output:
            task_dataset.append({
                "case_history": case_history,
                "label": label
            })
        else:
            tokenized_outputs = pre_tk.history_to_ids_sequence(case_history, vocab)
            task_dataset.append({
                "input_ids": tokenized_outputs[0],
                "positions": tokenized_outputs[1],
                "label": label
            })

    return task_dataset

def create_treatment_plan_effectiveness_prediction_task_dataset(patient, vocab, drug_mapping_table, disease_list, chronic_bad_outcome, treatment_length=365, time_window=3650, history_days=1825, raw_output=False):
    task_dataset = []
    history = patient["history"]
    target_visits = [(idx, visit) for idx, visit in enumerate(history) if visit["visit_type"] in ["cd", "dd"] and contain_codes(visit, disease_list)]

    if len(target_visits) < 2:
        return task_dataset

    first_idx, first_target_visit = target_visits[0]
    end_treatment_idx = -1
    treatment_start_date = first_target_visit["visit_date"]

    if first_target_visit["visit_type"] == "cd" and not valid_cd(first_target_visit, drug_mapping_table):
        return task_dataset
    if first_target_visit["visit_type"] == "dd" and not valid_dd(first_target_visit):
        return task_dataset

    for idx, visit in enumerate(history[first_idx+1:]):
        current_date = visit["visit_date"]
        current_treatment_length = pre_tk.day_difference(treatment_start_date, current_date)
        if current_treatment_length >= treatment_length:
            end_treatment_idx = idx
            break

    future_visits = create_post_history_window(history, end_treatment_idx, duration=time_window)
    label = 1 if contain_disease(future_visits, chronic_bad_outcome) else 0
    case_history = create_pre_history_window(history, end_treatment_idx, duration=history_days)

    if raw_output:
        task_dataset.append({
            "case_history": case_history,
            "label": label
        })
    else:
        tokenized_outputs = pre_tk.history_to_ids_sequence(case_history, vocab)
        task_dataset.append({
            "input_ids": tokenized_outputs[0],
            "positions": tokenized_outputs[1],
            "label": label
        })

    return task_dataset

def create_disease_screening_task_dataest(patients, vocab, target_disease, time_window_year=1, history_len_year=5, threshold=0, post_discharge=False, raw_output=False):
    def create_disease_task_sample(disease_patient):
        task_dataset = []
        history = disease_patient["history"]
        first_target_disease_index = disease_patient["first_target_disease_index"]
        first_target_disease_date = history[first_target_disease_index]["visit_date"]
        one_year_before_history = [visit for visit in history[:first_target_disease_index] if pre_tk.ordered_day_difference(visit["visit_date"], first_target_disease_date, time_window_year * 365)]
        if len(one_year_before_history) < 3:
            return None
        # case_history = create_pre_history_window(one_year_before_history, len(one_year_before_history)-1, duration=history_len_year * 365)

        # 两个窗口是否过于相似
        window_a = create_pre_history_window(one_year_before_history, len(one_year_before_history)-1, duration=history_len_year * 365)
        window_b = create_pre_history_window(one_year_before_history, len(one_year_before_history)-2, duration=history_len_year * 365)

        token_a = pre_tk.history_to_ids_sequence(window_a, vocab)
        token_b = pre_tk.history_to_ids_sequence(window_b, vocab)
        task_dataset.append({
            "anchor_input_ids": token_a[0],
            "anchor_positions": token_a[1],

            "positive_input_ids": token_b[0],
            "positive_positions": token_b[1],

            "label": 1,
            "patient_id": disease_patient["patient_id"]
        })
        return task_dataset

    def create_disease_task_sample_post_discharge(disease_patient):
        """Post-discharge mode: predict disease after discharge (EHRSHOT style)"""
        task_dataset = []
        history = disease_patient["history"]

        # Get all hospitalization visits
        dd_visits = [(idx, visit) for idx, visit in enumerate(history) if visit["visit_type"] == "dd"]

        for idx, visit in dd_visits:
            if not valid_dd(visit):
                continue

            # Check if patient already has the disease before or at discharge
            history_before_discharge = history[:idx + 1]
            if contain_disease(history_before_discharge, target_disease):
                continue  # Skip if patient already has the disease

            # Check future visits within time window after discharge
            future_visits = create_post_history_window(history, idx, duration=time_window_year * 365)

            # Label: 1 if first diagnosis occurs within time window, 0 otherwise
            if not contain_disease(future_visits, target_disease):
                continue  # Only create positive samples

            # Use history up to discharge
            # case_history = create_pre_history_window(history, idx, duration=history_len_year * 365)

            if len(history_before_discharge) < 3:
                return None
            # case_history = create_pre_history_window(one_year_before_history, len(one_year_before_history)-1, duration=history_len_year * 365)

            # 两个窗口是否过于相似
            window_a = create_pre_history_window(history_before_discharge, len(history_before_discharge)-1, duration=history_len_year * 365)
            window_b = create_pre_history_window(history_before_discharge, len(history_before_discharge)-2, duration=history_len_year * 365)

            token_a = pre_tk.history_to_ids_sequence(window_a, vocab)
            token_b = pre_tk.history_to_ids_sequence(window_b, vocab)
            task_dataset.append({
                "anchor_input_ids": token_a[0],
                "anchor_positions": token_a[1],

                "positive_input_ids": token_b[0],
                "positive_positions": token_b[1],

                "label": 1,
                "patient_id": disease_patient["patient_id"]
            })
            return task_dataset



    def create_non_disease_task_sample(disease_free_patient):
        task_dataset = []
        history = disease_free_patient["history"]
        target_control_index = len(history) - 1
        target_control_date = history[target_control_index]["visit_date"]
        one_year_before_history = [visit for visit in history[:target_control_index] if pre_tk.ordered_day_difference(visit["visit_date"], target_control_date, time_window_year * 365)]
        if len(one_year_before_history) < 3:
            return None
        # case_history = create_pre_history_window(one_year_before_history, len(one_year_before_history)-1, duration=history_len_year * 365)

        window_a = create_pre_history_window(one_year_before_history, len(one_year_before_history)-1, duration=history_len_year * 365)
        window_b = create_pre_history_window(one_year_before_history, len(one_year_before_history)-2, duration=history_len_year * 365)

        token_a = pre_tk.history_to_ids_sequence(window_a, vocab)
        token_b = pre_tk.history_to_ids_sequence(window_b, vocab)
        if raw_output:
            task_dataset.append({
                "window_a": window_a,
                "window_b": window_b,
                "label": 1
            })
        else:
            task_dataset.append({
                "anchor_input_ids": token_a[0],
                "anchor_positions": token_a[1],

                "positive_input_ids": token_b[0],
                "positive_positions": token_b[1],

                "label": 0,
                "patient_id": disease_free_patient["patient_id"]
            })
        return task_dataset


    def create_non_disease_task_sample_post_discharge(disease_free_patient):
        """Post-discharge mode: negative samples from patients without disease"""
        task_dataset = []
        history = disease_free_patient["history"]

        # Get all hospitalization visits
        dd_visits = [(idx, visit) for idx, visit in enumerate(history) if visit["visit_type"] == "dd"]

        for idx, visit in dd_visits:
            if not valid_dd(visit):
                continue

            # Check future visits within time window after discharge
            future_visits = create_post_history_window(history, idx, duration=time_window_year * 365)

            # Only create sample if no disease in future window
            if contain_disease(future_visits, target_disease):
                continue
            if len(history) < 3:
                return None
            # case_history = create_pre_history_window(one_year_before_history, len(one_year_before_history)-1, duration=history_len_year * 365)

            # 两个窗口是否过于相似
            window_a = create_pre_history_window(history, len(history)-1, duration=history_len_year * 365)
            window_b = create_pre_history_window(history, len(history)-2, duration=history_len_year * 365)

            token_a = pre_tk.history_to_ids_sequence(window_a, vocab)
            token_b = pre_tk.history_to_ids_sequence(window_b, vocab)
            task_dataset.append({
                "anchor_input_ids": token_a[0],
                "anchor_positions": token_a[1],

                "positive_input_ids": token_b[0],
                "positive_positions": token_b[1],

                "label": 0,
                "patient_id": disease_free_patient["patient_id"]
            })
            return task_dataset



    # Locate first disease diagnosis
    patients_with_disease_info = patients.map(lambda x:add_disease_info_to_patients(x, target_disease))

    if post_discharge:
        # Post-discharge mode (EHRSHOT style)
        target_disease_patients = patients_with_disease_info.filter(lambda x:len(x["target_disease_index"]) > threshold).cache()
        disease_free_patients = patients_with_disease_info.filter(lambda x:len(x["target_disease_index"]) == 0).cache()
        task_samples_with_disease = target_disease_patients.map(create_disease_task_sample_post_discharge)
        task_samples_without_disease = disease_free_patients.map(create_non_disease_task_sample_post_discharge)
    else:
        # Original mode (disease risk prediction)
        target_disease_patients = patients_with_disease_info.filter(lambda x:len(x["target_disease_index"]) > threshold).cache()
        disease_free_patients = patients_with_disease_info.filter(lambda x:len(x["target_disease_index"]) == 0).cache()
        control_fetch_keys = set(target_disease_patients.map(lambda x:x["control_fetch_key"]).distinct().collect())
        control_disease_patients = disease_free_patients.map(lambda x:map_control_patient(x, control_fetch_keys)).filter(lambda x:x).cache()
        task_samples_with_disease = target_disease_patients.map(create_disease_task_sample)
        task_samples_without_disease = control_disease_patients.map(create_non_disease_task_sample)
    task_samples = task_samples_with_disease.union(task_samples_without_disease)

    return task_samples


if __name__ == "__main__":
    args = parse_arguments()

    # Parse comma-separated inputs
    disease_types = [dt.strip() for dt in args.disease_types.split(',')] if args.disease_types else []
    time_window_years = [int(year.strip()) for year in args.time_window_years.split(',')]

    # Validate disease types for disease_screening task
    if args.task_type in ['disease_screening', 'drug_effectiveness', 'treatment_plan_effectiveness'] and not disease_types:
        raise ValueError(f"{args.task_type} task requires --disease_types argument")

    valid_disease_types = list(disease_code_table.keys())
    for disease_type in disease_types:
        if disease_type not in valid_disease_types:
            raise ValueError(f"Invalid disease type: {disease_type}. Valid options: {valid_disease_types}")

    print(f"Starting NHIRD task creation with the following parameters:")
    print(f"  Task type: {args.task_type}")
    if disease_types:
        print(f"  Disease types: {disease_types}")
    if args.task_type == 'disease_screening':
        print(f"  Time window years: {time_window_years}")
        print(f"  Mode: {'Post-discharge (EHRSHOT)' if args.post_discharge else 'Disease risk prediction'}")
    if args.task_type in ['readmission', 'drug_effectiveness']:
        print(f"  Time window (days): {args.time_window}")
    if args.task_type in ['readmission', 'mortality', 'length_of_stay', 'long_length_of_stay', 'icu_transfer']:
        use_icu_str = "ICU only" if args.use_icu else "All admissions"
        print(f"  Filter: {use_icu_str}")
    print(f"  History length (years): {args.history_len_year}")
    print(f"  Threshold: {args.threshold}")
    print(f"  Output mode: {'Raw (no tokenization)' if args.raw_output else 'Tokenized'}")
    if args.sample:
        print(f"  Sample size: {args.sample} data points per task")

    # Initialize Spark
    spark = SparkSession.builder.appName("NHIRD Task Creation").getOrCreate()
    sc = spark.sparkContext

    # Load vocabulary and drug mapping table
    vocab = json.load(open(args.vocab_path))
    drug_mapping_table = json.load(open(args.drug_mapping_path))

    # Load patient data once from provided input path
    patients = sc.textFile(args.input_path).map(json.loads).cache()

    # Counter for total datasets created
    total_datasets_created = 0

    # Execute based on task type
    if args.task_type == "disease_screening":
        # Iterate through all combinations of disease types and time windows
        for disease_type in disease_types:
            for time_window_year in time_window_years:
                print(f"\n{'='*60}")
                print(f"Processing: {disease_type} disease screening with {time_window_year}-year time window")
                print(f"{'='*60}")

                # Get target disease codes
                target_disease_codes = disease_code_table[disease_type]
                print(f"Target disease codes: {target_disease_codes}")

                # Generate output path
                output_path = generate_output_path(args.output_base_path, args.task_type, disease_type,
                                                  time_window_year, post_discharge=args.post_discharge,
                                                  raw_output=args.raw_output, sample=args.sample)
                print(f"Output path: {output_path}")

                # Create disease screening dataset
                mode_str = "post-discharge" if args.post_discharge else "disease risk prediction"
                print(f"Creating disease screening dataset ({mode_str})...")
                disease_screening_dataset = create_disease_screening_task_dataest(
                    patients=patients,
                    vocab=vocab,
                    target_disease=target_disease_codes,
                    time_window_year=time_window_year,
                    history_len_year=args.history_len_year,
                    threshold=args.threshold,
                    post_discharge=args.post_discharge,
                    raw_output=args.raw_output
                )

                # Flatten and convert to JSON
                output_dataset = disease_screening_dataset.filter(lambda x: x is not None)
                output_dataset = output_dataset.flatMap(lambda x: x)
                # output_dataset = disease_screening_dataset.flatMap(lambda x: x)

                # Sample if specified
                if args.sample:
                    output_dataset = sc.parallelize(output_dataset.take(args.sample))

                output_dataset = output_dataset.map(json.dumps)

                # Save the dataset
                output_dataset.saveAsTextFile(output_path, compressionCodecClass="org.apache.hadoop.io.compress.GzipCodec")
                print(f"Dataset saved to {output_path}")

                total_datasets_created += 1

    elif args.task_type == "readmission":
        print(f"\n{'='*60}")
        print(f"Processing: Readmission prediction task")
        print(f"{'='*60}")

        # Generate output path
        output_path = generate_output_path(args.output_base_path, args.task_type,
                                          time_window=args.time_window, use_icu=args.use_icu,
                                          raw_output=args.raw_output, sample=args.sample)
        print(f"Output path: {output_path}")

        # Create readmission dataset
        print("Creating readmission dataset...")
        readmission_dataset = patients.map(lambda x: create_readmission_task_dataset(
            x, vocab, use_icu=args.use_icu, time_window=args.time_window,
            history_len_year=args.history_len_year, raw_output=args.raw_output
        ))

        # Flatten and convert to JSON
        output_dataset = readmission_dataset.flatMap(lambda x: x)

        # Sample if specified
        if args.sample:
            output_dataset = sc.parallelize(output_dataset.take(args.sample))

        output_dataset = output_dataset.map(json.dumps)

        # Save the dataset
        output_dataset.saveAsTextFile(output_path, compressionCodecClass="org.apache.hadoop.io.compress.GzipCodec")
        print(f"Dataset saved to {output_path}")

        total_datasets_created += 1

    elif args.task_type == "mortality":
        print(f"\n{'='*60}")
        print(f"Processing: Mortality prediction task")
        print(f"{'='*60}")

        # Generate output path
        output_path = generate_output_path(args.output_base_path, args.task_type, use_icu=args.use_icu,
                                          raw_output=args.raw_output, sample=args.sample)
        print(f"Output path: {output_path}")

        # Create mortality dataset
        print("Creating mortality dataset...")
        mortality_dataset = patients.map(lambda x: create_mortality_prediction_task_dataset(
            x, vocab, use_icu=args.use_icu, history_len_year=args.history_len_year,
            raw_output=args.raw_output
        ))

        # Flatten and convert to JSON
        output_dataset = mortality_dataset.flatMap(lambda x: x)

        # Sample if specified
        if args.sample:
            output_dataset = sc.parallelize(output_dataset.take(args.sample))

        output_dataset = output_dataset.map(json.dumps)

        # Save the dataset
        output_dataset.saveAsTextFile(output_path, compressionCodecClass="org.apache.hadoop.io.compress.GzipCodec")
        print(f"Dataset saved to {output_path}")

        total_datasets_created += 1

    elif args.task_type == "length_of_stay":
        print(f"\n{'='*60}")
        print(f"Processing: Length of stay prediction task")
        print(f"{'='*60}")

        # Generate output path
        output_path = generate_output_path(args.output_base_path, args.task_type, use_icu=args.use_icu,
                                          raw_output=args.raw_output, sample=args.sample)
        print(f"Output path: {output_path}")

        # Create length of stay dataset
        print("Creating length of stay dataset...")
        los_dataset = patients.map(lambda x: create_length_of_stay_task_dataset(
            x, vocab, use_icu=args.use_icu, history_len_year=args.history_len_year,
            raw_output=args.raw_output
        ))

        # Flatten and convert to JSON
        output_dataset = los_dataset.flatMap(lambda x: x)

        # Sample if specified
        if args.sample:
            output_dataset = sc.parallelize(output_dataset.take(args.sample))

        output_dataset = output_dataset.map(json.dumps)

        # Save the dataset
        output_dataset.saveAsTextFile(output_path, compressionCodecClass="org.apache.hadoop.io.compress.GzipCodec")
        print(f"Dataset saved to {output_path}")

        total_datasets_created += 1

    elif args.task_type == "long_length_of_stay":
        print(f"\n{'='*60}")
        print(f"Processing: Long length of stay prediction task")
        print(f"{'='*60}")

        # Generate output path
        output_path = generate_output_path(args.output_base_path, args.task_type, use_icu=args.use_icu,
                                          raw_output=args.raw_output, sample=args.sample)
        print(f"Output path: {output_path}")

        # Create long length of stay dataset
        print("Creating long length of stay dataset...")
        long_los_dataset = patients.map(lambda x: create_long_length_of_stay_task_dataset(
            x, vocab, use_icu=args.use_icu, history_len_year=args.history_len_year,
            raw_output=args.raw_output
        ))

        # Flatten and convert to JSON
        output_dataset = long_los_dataset.flatMap(lambda x: x)

        # Sample if specified
        if args.sample:
            output_dataset = sc.parallelize(output_dataset.take(args.sample))

        output_dataset = output_dataset.map(json.dumps)

        # Save the dataset
        output_dataset.saveAsTextFile(output_path, compressionCodecClass="org.apache.hadoop.io.compress.GzipCodec")
        print(f"Dataset saved to {output_path}")

        total_datasets_created += 1

    elif args.task_type == "icu_transfer":
        print(f"\n{'='*60}")
        print(f"Processing: ICU transfer prediction task")
        print(f"{'='*60}")

        # Generate output path
        output_path = generate_output_path(args.output_base_path, args.task_type,
                                          raw_output=args.raw_output, sample=args.sample)
        print(f"Output path: {output_path}")

        # Create ICU transfer dataset
        print("Creating ICU transfer dataset...")
        icu_transfer_dataset = patients.map(lambda x: create_icu_transfer_task_dataset(
            x, vocab, history_len_year=args.history_len_year, raw_output=args.raw_output
        ))

        # Flatten and convert to JSON
        output_dataset = icu_transfer_dataset.flatMap(lambda x: x)

        # Sample if specified
        if args.sample:
            output_dataset = sc.parallelize(output_dataset.take(args.sample))

        output_dataset = output_dataset.map(json.dumps)

        # Save the dataset
        output_dataset.saveAsTextFile(output_path, compressionCodecClass="org.apache.hadoop.io.compress.GzipCodec")
        print(f"Dataset saved to {output_path}")

        total_datasets_created += 1

    elif args.task_type == "drug_recommendation":
        print(f"\n{'='*60}")
        print(f"Processing: Drug recommendation task")
        print(f"{'='*60}")

        # Generate output path
        output_path = generate_output_path(args.output_base_path, args.task_type,
                                          raw_output=args.raw_output, sample=args.sample)
        print(f"Output path: {output_path}")

        # Create drug recommendation dataset
        print("Creating drug recommendation dataset...")
        drug_rec_dataset = patients.map(lambda x: create_drug_recommendation_task_dataset(
            x, vocab, drug_mapping_table, history_len_year=args.history_len_year,
            raw_output=args.raw_output
        ))

        # Flatten and convert to JSON
        output_dataset = drug_rec_dataset.flatMap(lambda x: x)

        # Sample if specified
        if args.sample:
            output_dataset = sc.parallelize(output_dataset.take(args.sample))

        output_dataset = output_dataset.map(json.dumps)

        # Save the dataset
        output_dataset.saveAsTextFile(output_path, compressionCodecClass="org.apache.hadoop.io.compress.GzipCodec")
        print(f"Dataset saved to {output_path}")

        total_datasets_created += 1

    elif args.task_type == "drug_effectiveness":
        for disease_type in disease_types:
            print(f"\n{'='*60}")
            print(f"Processing: Drug effectiveness prediction for {disease_type}")
            print(f"{'='*60}")

            # Get disease and bad outcome codes
            disease_codes = disease_code_table[disease_type]
            bad_outcome_codes = chronic_bad_outcome_table.get(disease_type, [])

            if not bad_outcome_codes:
                print(f"Warning: No bad outcome codes defined for {disease_type}, skipping...")
                continue

            print(f"Disease codes: {disease_codes}")
            print(f"Bad outcome codes: {bad_outcome_codes}")

            # Generate output path
            output_path = generate_output_path(args.output_base_path, args.task_type, disease_type,
                                              raw_output=args.raw_output, sample=args.sample)
            print(f"Output path: {output_path}")

            # Create drug effectiveness dataset
            print("Creating drug effectiveness dataset...")
            drug_eff_dataset = patients.map(lambda x: create_drug_effectiveness_prediction_task_dataset(
                x, vocab, drug_mapping_table, disease_codes, bad_outcome_codes,
                time_window=args.time_window, history_days=args.history_len_year * 365,
                raw_output=args.raw_output
            ))

            # Flatten and convert to JSON
            output_dataset = drug_eff_dataset.flatMap(lambda x: x)

            # Sample if specified
            if args.sample:
                output_dataset = sc.parallelize(output_dataset.take(args.sample))

            output_dataset = output_dataset.map(json.dumps)

            # Save the dataset
            output_dataset.saveAsTextFile(output_path, compressionCodecClass="org.apache.hadoop.io.compress.GzipCodec")
            print(f"Dataset saved to {output_path}")

            total_datasets_created += 1

    elif args.task_type == "treatment_plan_effectiveness":
        for disease_type in disease_types:
            print(f"\n{'='*60}")
            print(f"Processing: Treatment plan effectiveness for {disease_type}")
            print(f"{'='*60}")

            # Get disease and bad outcome codes
            disease_codes = disease_code_table[disease_type]
            bad_outcome_codes = chronic_bad_outcome_table.get(disease_type, [])

            if not bad_outcome_codes:
                print(f"Warning: No bad outcome codes defined for {disease_type}, skipping...")
                continue

            print(f"Disease codes: {disease_codes}")
            print(f"Bad outcome codes: {bad_outcome_codes}")

            # Generate output path
            output_path = generate_output_path(args.output_base_path, args.task_type, disease_type,
                                              raw_output=args.raw_output, sample=args.sample)
            print(f"Output path: {output_path}")

            # Create treatment plan effectiveness dataset
            print("Creating treatment plan effectiveness dataset...")
            treatment_eff_dataset = patients.map(lambda x: create_treatment_plan_effectiveness_prediction_task_dataset(
                x, vocab, drug_mapping_table, disease_codes, bad_outcome_codes,
                raw_output=args.raw_output
            ))

            # Flatten and convert to JSON
            output_dataset = treatment_eff_dataset.flatMap(lambda x: x)

            # Sample if specified
            if args.sample:
                output_dataset = sc.parallelize(output_dataset.take(args.sample))

            output_dataset = output_dataset.map(json.dumps)

            # Save the dataset
            output_dataset.saveAsTextFile(output_path, compressionCodecClass="org.apache.hadoop.io.compress.GzipCodec")
            print(f"Dataset saved to {output_path}")

            total_datasets_created += 1

    print(f"\n{'='*60}")
    print(f"All NHIRD task creation completed successfully!")
    print(f"Total datasets created: {total_datasets_created}")
    print(f"{'='*60}")

    spark.stop()
