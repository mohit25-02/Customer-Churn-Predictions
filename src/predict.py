import joblib
import pandas as pd

model = joblib.load("models/churn_model.pkl")


def predict_customer(data_dict):
    df = pd.DataFrame([data_dict])
    prediction = model.predict(df)
    return prediction[0]