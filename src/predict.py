from pathlib import Path
import pandas as pd
import joblib

root_dir = Path(__file__).resolve().parent.parent
models_dir = root_dir / "models"

# Load model and encoders

model = joblib.load(models_dir / "feasibility_model.pkl")
encoders = joblib.load(models_dir / "encoders.pkl")

# User input

user_input = {
"Market_Potential": "High",
"Competition_Level": "High",
"Technology_Readiness": "High",
"Patent_Potential": "High",
"Research_Contribution": "Medium",
"Risk_Level": "Medium"
}

# Convert to DataFrame

input_df = pd.DataFrame([user_input])

# Encode input values

for col in input_df.columns:
    input_df[col] = input_df[col].astype(str)
    valid_labels = set(encoders[col].classes_)
    invalid_labels = set(input_df[col]) - valid_labels
    if invalid_labels:
        raise ValueError(
            f"Invalid input for '{col}': {sorted(invalid_labels)}. "
            f"Valid values are: {sorted(valid_labels)}."
        )
    input_df[col] = encoders[col].transform(input_df[col])

# Prediction

score = model.predict(input_df)[0]

print(f"Predicted Feasibility Score: {score:.2f}")

# Guidance

if score >= 80:
 print("Startup Guidance: Highly Recommended")
elif score >= 65:
 print("Startup Guidance: Moderately Feasible")
else:
 print("Startup Guidance: High Risk")
