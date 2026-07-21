import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier


def train_model(file_path):
    df = pd.read_csv(file_path)

    X = df.drop(columns=["filename", "label"])
    y = df["label"]

    encoder = LabelEncoder()
    y = encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )

    model.fit(X_train, y_train)

    joblib.dump(model, "../output/best_model.joblib")
    joblib.dump(scaler, "../output/scaler.joblib")
    joblib.dump(encoder, "../output/label_encoder.joblib")

    print("Training completed successfully.")


if __name__ == "__main__":
    train_model("../data/features_30_sec.csv")