import datetime
import json
import argparse
import pickle
import math
import numpy as np
import datetime
import sys
from collections import Counter
from pyspark import SparkContext, SparkConf
from pathlib import Path

"""

It is better to write all functions into a single spark submit file.
Otherwise, you have to use --py_files arguments when submitting spark job.
See: https://spark.apache.org/docs/latest/api/python/user_guide/python_packaging.html

For me, I choose the more convenient way - put everything into one file.

Usage:
spark-submit --master spark://ghjk3695-gu-spark-master-125:7077 --executor-memory 60g pretokenize.py s3a://dataset/nhird-all/all_visits s3a://dataset/nhird-all/all_visits_tokenized vocabulary.json 4096

"""

YEARS = {"_<5y": 5, **{f"_{i - 5}-{i}y": i for i in range(10, 101, 5)}}
YEAR_NAMES = list(YEARS.keys()) + ["_>100y"]
YEAR_BINS = list(YEARS.values())
SEX_SYMBOLS = {"M":"SEX_M", "F":"SEX_F","U":"SEX_U"}
LLM_SYMBOLS = ["PAD", "SEP", "EOS"]

def day_difference(date1,date2):
    date1 = datetime.datetime.strptime(date1,"%Y%m%d")
    if len(date2) == 6:  # Format: yyyymm
        date2 += "01"
    elif len(date2) == 4:  # Format: yyyy
        date2 += "0101"

    date2 = datetime.datetime.strptime(date2, "%Y%m%d")
    return abs((date2-date1).days)

def calculate_age(birth, visit_date):
    # Extract year and month from the birthday and fee_ym strings
    birth_year = int(birth[:4])
    fee_year = int(visit_date[:4])
    year_diff = fee_year - birth_year
    # The total age is just the year difference, as months are not needed for approximate age
    return year_diff

def standardize_codes(input_list):

    # Helper function to recursively flatten the list
    def flatten(lst):
        for item in lst:
            if isinstance(item, list):
                yield from flatten(item)  # Recursively flatten if the item is a list
            else:
                yield item

    # Flatten the list and filter out None and empty strings, then convert everything to string
    flattened_list = list(flatten(input_list))
    standardized_list = [str(item) for item in flattened_list if item not in [None, ""]]

    return standardized_list

def generate_codes(visit):

    if visit["visit_type"] == "cd":
        icd_diag_codes = [visit["acode_icd9_1"], visit["acode_icd9_2"], visit["acode_icd9_3"]]
        icd_op_codes = [visit["icd_op_code"]]
        drug_codes = [oo["drug_no"] for oo in visit["order_info"]]
    elif visit["visit_type"] == "dd":
        icd_diag_codes = [
            visit["icd9cm_code"], visit["icd9cm_code_1"], visit["icd9cm_code_2"], visit["icd9cm_code_3"],
            visit["icd9cm_code_4"]]
        icd_op_codes = [ visit["icd_op_code"], visit["icd_op_code_1"], visit["icd_op_code_2"],
            visit["icd_op_code_3"], visit["icd_op_code_4"]
        ]
        drug_codes = [do["order_code"] for do in visit["order_info"]]
    elif visit["visit_type"] == "gd":
        icd_diag_codes = [visit["icd9cm_code"], visit["icd9cm_code1"]]
        icd_op_codes = []
        drug_codes = [go["drug_no"] for go in visit["order_info"]]

    return standardize_codes(icd_diag_codes),standardize_codes(icd_op_codes),standardize_codes(drug_codes)


def convert_code_to_text(codes,mapping):
    text = []
    for code in codes:
        t = ""
        if code in mapping and mapping[code]!="":
            try:
                t = mapping[code]["name_eng"]
            except:
                t = mapping[code]["drug_name"]
            if type(t) == str:
                text.append(t)
    return text


def age_to_year_token(age):
    i = np.digitize(age, YEAR_BINS)
    return YEAR_NAMES[i]

# def history_to_temporal_sequence(history, tokenizer,mapping, max_len=2048):
#     visit_text_sequence = []

#     drug_mapping = mapping[0]
#     icd_diag_mapping = mapping[1]
#     icd_op_mapping = mapping[2]

#     for i, visit in enumerate(history):
#         icd_diag_codes,icd_op_codes,drug_codes = generate_codes(visit)

#         icd_diag_text = convert_code_to_text(icd_diag_codes,icd_diag_mapping)
#         icd_op_text = convert_code_to_text(icd_op_codes,icd_op_mapping)
#         drug_text = convert_code_to_text(drug_codes,drug_mapping)
#         single_visit_text = icd_diag_text + icd_op_text + drug_text
#         visit_text_sequence.append(",".join(single_visit_text))

#     #generate age code:
#     age = calculate_age(history[0]['id_birthday'],history[0]['fee_ym'])
#     #generate gender code:
#     if "id_sex" not in history[0]:
#         gender = history[0]['sex']
#     else:
#         gender = history[0]['id_sex']
#     if gender not in ['M','F']:
#         gender = 'U'
#     prefix = ["age:"+str(age),"gender:"+gender]
#     prefix_text = ",".join(prefix)
#     visit_text_sequence = [prefix_text]+visit_text_sequence

#     visit_ids_sequence = tokenizer.encode(" | ".join(visit_text_sequence), eos=True).tolist()

#     return visit_ids_sequence


def history_to_temporal_sequence(history, tokenizer,mapping,max_len=2048):
    visit_text_sequence = []

    drug_mapping = mapping[0]
    icd_diag_mapping = mapping[1]
    icd_op_mapping = mapping[2]

    for i, visit in enumerate(history):

        icd_diag_codes,icd_op_codes,drug_codes = generate_codes(visit)
        icd_diag_text = convert_code_to_text(icd_diag_codes,icd_diag_mapping)
        icd_op_text = convert_code_to_text(icd_op_codes,icd_op_mapping)
        drug_text = convert_code_to_text(drug_codes,drug_mapping)
        single_visit_text = icd_diag_text + icd_op_text + drug_text
        visit_text_sequence.append(",".join(single_visit_text))


    #generate age code:
    age = calculate_age(history[0]['id_birthday'],history[0]['visit_date'])
    #generate gender code:
    if "id_sex" not in history[0]:
        gender = history[0]['sex']
    else:
        gender = history[0]['id_sex']
    if gender not in ['M','F']:
        gender = 'U'
    prefix = ["age:"+str(age),"gender:"+gender]
    prefix_text = ",".join(prefix)
    visit_text_sequence = [prefix_text]+visit_text_sequence+[tokenizer.eos_token]

    visit_ids_sequence = tokenizer.encode(" | ".join(visit_text_sequence), add_special_tokens=True, max_len=max_len)
    return visit_ids_sequence






if __name__ == "__main__":
    conf = SparkConf().setAppName("Tokenize patients")
    sc = SparkContext(conf=conf)

    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", type=str,default="s3a://dataset/nhird-all/all_visits")
    parser.add_argument("--output_path", type=str,default="s3a://dataset/nhird-all/all_visits_tokenized_text_complete")
    parser.add_argument("--drug_mapping_file_path", type=str, default="/home/gu-healthcare/Lightning-Pretrain/data/nhird/drug_mapping_table.json" )
    parser.add_argument("--icd_diag_mapping_file_path", type=str, default="/home/gu-healthcare/Lightning-Pretrain/data/nhird/icd_diag_mapping_table.json" )
    parser.add_argument("--icd_op_mapping_file_path", type=str, default="/home/gu-healthcare/Lightning-Pretrain/data/nhird/icd_op_mapping_table.json" )
    parser.add_argument("--tokenizer_dir", type=Path, default="/home/gu-healthcare/Lightning-Pretrain/checkpoints/EleutherAI/pythia-70m")
    parser.add_argument("--max_seq_len",type=int,default=2048)
    args = parser.parse_args()

    input_path = args.input_path
    output_path = args.output_path
    max_seq_len = args.max_seq_len

    print("Loading tokenizer...")
    # tokenizer = Tokenizer(args.tokenizer_dir)
    from transformers import BioGptTokenizer
    tokenizer = BioGptTokenizer.from_pretrained("microsoft/biogpt")

    # Spark can load vocab file and pass to the cluster during computation
    with open(args.drug_mapping_file_path, 'r') as file:
        drug_mapping = json.load(file)
    with open(args.icd_diag_mapping_file_path, 'r') as file:
        icd_diag_mapping = json.load(file)
    with open(args.icd_op_mapping_file_path, 'r') as file:
        icd_op_mapping = json.load(file)

    all_visits = sc.textFile(input_path).map(json.loads)
    tokenized_all_patients = all_visits.map(lambda x:history_to_temporal_sequence(x["history"], tokenizer,(drug_mapping,icd_diag_mapping,icd_op_mapping), max_len=max_seq_len)).map(lambda x:{"input_ids":x})

    # For output, "compressionCodecClass" is to tell which compression format; e.g., "org.apache.hadoop.io.compress.GzipCodec" is gzip
    tokenized_all_patients.map(json.dumps).saveAsTextFile(output_path, compressionCodecClass="org.apache.hadoop.io.compress.GzipCodec")

    print("Success!")
