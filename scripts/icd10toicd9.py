# import pandas as pd

# def map_icd10_to_icd9(icd10_code, df):
#     """
#     Map an ICD-10 code to ICD-9 using the provided dataframe.

#     Parameters:
#         icd10_code (str): ICD-10 code to map
#         df (pd.DataFrame): DataFrame containing mapping columns

#     Returns:
#         str or None: ICD-9 code if found, otherwise None
#     """
#     match = df[df["icd10cm"] == icd10_code]

#     if not match.empty:
#         return match.iloc[0]["icd9cm"]
#     else:
#         return None


# if __name__ == "__main__":
#     # Read CSV as dataframe
#     df = pd.read_csv("icd10toicd9gem.csv")

#     # Example usage
#     icd10 = "0016070"
#     icd9 = map_icd10_to_icd9(icd10, df)

#     print(f"ICD10: {icd10} -> ICD9: {icd9}")



import pandas as pd

def map_icd10_to_icd9(icd10_code, mapping):
    return mapping.get(icd10_code, None)

def build_icd10_to_icd9_map(df):
    return dict(zip(df["icd10cm"], df["icd9cm"]))


if __name__ == "__main__":
    df = pd.read_csv(
        "icd10toicd9gem.csv",
        dtype={"icd10cm": str, "icd9cm": str}
    )

    icd_map = build_icd10_to_icd9_map(df)

    icd10 = "0016070"
    icd9 = map_icd10_to_icd9(icd10, icd_map)

    print(f"ICD10: {icd10} -> ICD9: {icd9}")
