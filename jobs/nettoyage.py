"""Nettoyage et recodage communs à tous les jobs (mêmes règles que le notebook 02)."""
import numpy as np
import pandas as pd

FEATURES_MODEL = ["education", "age", "hours_per_week", "occupation", "capital_gain", "marital_status"]
TARGET = "income"


def clean_data(df_input):
    df = df_input.copy()
    df.columns = df.columns.str.replace("-", "_", regex=False)

    for c in ["occupation", "workclass", "native_country"]:
        df[c] = df[c].astype(str).str.replace("?", "Non renseigné", regex=False)

    df["age"] = pd.cut(df["age"], bins=[0, 18, 30, 50, 65, float("inf")],
                       labels=["Moins de 18 ans", "18-29 ans", "30-49 ans", "50-64 ans", "65 ans et plus"],
                       right=False)

    df["capital_gain"] = np.where(df["capital_gain"] > 0, "Gain de capital", "Pas de gain de capital")
    df["capital_loss"] = np.where(df["capital_loss"] > 0, "Perte de capital", "Pas de perte de capital")

    df["hours_per_week"] = pd.cut(df["hours_per_week"], bins=[0, 40, 50, float("inf")],
                                  labels=["under_employed", "normally_employed", "over_employed"],
                                  right=False)

    df["native_country"] = np.where(df["native_country"] == "United-States", "USA",
                                    np.where(df["native_country"] == "Non renseigné", "Non renseigné", "Not USA"))

    df["relationship"] = df["relationship"].replace({
        "Husband": "Married", "Wife": "Married", "Not-in-family": "Others", "Other-relative": "Others"
    })

    df["race"] = np.where(df["race"] == "White", "White", np.where(df["race"] == "Black", "Black", "Other"))

    df["occupation"] = df["occupation"].replace({
        "Tech-support": "White Collar", "Exec-managerial": "White Collar",
        "Prof-specialty": "White Collar", "Adm-clerical": "White Collar",
        "Craft-repair": "Blue Collar", "Handlers-cleaners": "Blue Collar",
        "Machine-op-inspct": "Blue Collar", "Transport-moving": "Blue Collar",
        "Priv-house-serv": "Blue Collar",
        "Protective-serv": "Protective Services", "Armed-Forces": "Protective Services",
        "Farming-fishing": "Agriculture",
        "Other-service": "Other", "Non renseigné": "Other"
    })

    df["workclass"] = df["workclass"].replace({
        "Local-gov": "Gov", "State-gov": "Gov", "Federal-gov": "Gov",
        "Self-emp-not-inc": "Self_emp", "Self-emp-inc": "Self_emp",
        "Without-pay": "Other", "Never-worked": "Other"
    })

    df["education"] = df["education"].replace({
        "Preschool": "Primary", "1st-4th": "Primary", "5th-6th": "Primary",
        "7th-8th": "Middle_Low", "9th": "Middle_Low", "10th": "Middle_Low",
        "11th": "Middle_Low", "12th": "Middle_Low",
        "HS-grad": "HighSchool_SomeCollege", "Some-college": "HighSchool_SomeCollege",
        "Assoc-voc": "HighSchool_SomeCollege", "Assoc-acdm": "HighSchool_SomeCollege",
        "Bachelors": "Higher", "Masters": "Higher", "Prof-school": "Higher", "Doctorate": "Higher"
    })

    df["marital_status"] = df["marital_status"].replace({
        "Married-civ-spouse": "Married", "Married-AF-spouse": "Married",
        "Never-married": "Never_married", "Married-spouse-absent": "Separated"
    })
    return df
