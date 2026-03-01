from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

from src.data_preprocessing import load_data, preprocess_data


def train():

    print("Loading dataset...")

    df = load_data("data/Telco-Customer-Churn.csv")
    df = preprocess_data(df)

    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Training model...")

    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    print("Model Accuracy:", acc)

    # Save model
    joblib.dump(model, "models/churn_model.pkl")

    print("Model saved successfully!")


if __name__ == "__main__":
    train()