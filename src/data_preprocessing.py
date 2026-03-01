import pandas as pd


def load_data(path):
    df = pd.read_csv(path)
    return df


def preprocess_data(df):

    # Remove customerID if exists
    if "customerID" in df.columns:
        df.drop("customerID", axis=1, inplace=True)

    # Convert TotalCharges
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    df.dropna(inplace=True)

    # Target encoding
    if "Churn" in df.columns:
        df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    # Convert categorical → numeric
    df = pd.get_dummies(df, drop_first=True)

    return df