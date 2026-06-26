import pandas as pd
import joblib

model = joblib.load("models/feasibility_model.pkl")
encoders = joblib.load("models/encoders.pkl")

def predict_score(features):

    input_df = pd.DataFrame([features])

    for col in input_df.columns:
        input_df[col] = encoders[col].transform(
            input_df[col]
        )

    score = model.predict(input_df)[0]

    return score