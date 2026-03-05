import pandas as pd


def analyze_dataset(df):

    analysis = {}

    analysis["rows"] = df.shape[0]

    analysis["columns"] = df.shape[1]

    analysis["missing_values"] = df.isnull().sum().sum()

    analysis["numerical_features"] = df.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    analysis["categorical_features"] = df.select_dtypes(
        include=["object"]
    ).columns.tolist()

    return analysis