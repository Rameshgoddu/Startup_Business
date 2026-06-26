from pathlib import Path
import pandas as pd
from sklearn.preprocessing import LabelEncoder

root_dir = Path(__file__).resolve().parent.parent
models_dir = root_dir / "models"
models_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(root_dir / "data" / "final_dataset.csv")

# Select Features

features = [
    "Market_Potential",
    "Competition_Level",
    "Technology_Readiness",
    "Patent_Potential",
    "Research_Contribution",
    "Risk_Level"
]

X = df[features].copy()

y = df["Feasibility_Score"]

# Encode Categorical Data

encoders = {}
for col in X.columns:
    encoder = LabelEncoder()
    column_values = X[col].astype(str)
    X[col] = encoder.fit_transform(column_values)
    encoders[col] = encoder

#Train/Test Split

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


#Train Random Forest

from sklearn.ensemble import RandomForestRegressor

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)


#Prediction

predictions = model.predict(X_test)


#Accuracy


from sklearn.metrics import mean_absolute_error, r2_score

print("MAE:", mean_absolute_error(y_test, predictions))
print("R2 Score:", r2_score(y_test, predictions))


#Save Model

import joblib

joblib.dump(model, models_dir / "feasibility_model.pkl")
joblib.dump(encoders, models_dir / "encoders.pkl")

print("Model and encoders saved successfully.")