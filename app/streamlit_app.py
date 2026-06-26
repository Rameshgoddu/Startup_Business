import sys
from pathlib import Path
import json

import streamlit as st
import pandas as pd
import joblib

root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))
sys.path.append(str(root_dir))

from src.llm_service import analyze_startup
from src.normalizer import normalize_features

# Page configuration

st.set_page_config(
page_title="AI Startup Advisor",
page_icon="🚀",
layout="centered"
)

# Load model and encoders

model = joblib.load("models/feasibility_model.pkl")
encoders = joblib.load("models/encoders.pkl")

st.title("🚀 AI Startup Advisor")

st.write(
"Describe your startup idea and let AI analyze it."
)

idea = st.text_area(
"Enter your startup idea",
height=150,
placeholder="Example: Food delivery startup in Bengaluru"
)

if st.button("Analyze Startup"):
    if not idea.strip():
        st.warning("Please enter a startup idea.")
    else:
        with st.spinner("Analyzing startup..."):
            try:
                features = analyze_startup(idea)

                if not isinstance(features, dict):
                    raise ValueError("LLM did not return a JSON object.")

                # Normalize LLM values
                features = normalize_features(features)

                st.subheader("🤖 LLM Analysis")
                st.json(features)

                input_df = pd.DataFrame([features])

                for col in input_df.columns:
                    input_df[col] = encoders[col].transform(
                        input_df[col]
                    )

                score = model.predict(input_df)[0]

                st.subheader("📈 ML Prediction")

                st.metric(
                    "Feasibility Score",
                    f"{score:.2f}"
                )

                if score >= 80:
                    st.success("Highly Recommended")
                elif score >= 65:
                    st.warning("Moderately Feasible")
                else:
                    st.error("High Risk")

            except Exception as e:
                st.error("Unable to process AI response.")
                st.text(str(e))

