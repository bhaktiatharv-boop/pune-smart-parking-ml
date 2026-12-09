import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "pune_parking_data.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "pune_rf_model.pkl")

def main():
    df = pd.read_csv(DATA_PATH)
    lot_mapping = {lot_id: idx for idx, lot_id in enumerate(sorted(df["lot_id"].unique()))}
    df["lot_code"] = df["lot_id"].map(lot_mapping)

    features = ["lot_code", "hour", "day_of_week", "day_of_month", "is_weekend", "traffic_level", "total_capacity"]
    X = df[features]
    y = df["available_slots"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    rf = RandomForestRegressor(n_estimators=80, max_depth=10, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)

    preds = rf.predict(X_test)
    mae = round(mean_absolute_error(y_test, preds), 2)
    r2 = round(r2_score(y_test, preds), 4)

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(
        {"model": rf, "lot_mapping": lot_mapping, "metrics": {"mae": mae, "r2": r2}},
        MODEL_PATH,
        compress=3,
    )
    print(f"[SUCCESS] Compressed model saved -> {MODEL_PATH} | MAE: {mae} | R2: {r2}")

if __name__ == "__main__":
    main()