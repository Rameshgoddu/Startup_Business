# Load the cleaned data

import pandas as pd

df = pd.read_csv(r"C:\Users\rames\Startup_Funding\data\cleaned_data.csv")

print(df.head())



#Create Market_Potential

def market_potential(amount):
    if amount >= 10000000:
        return "High"
    elif amount >= 1000000:
        return "Medium"
    else:
        return "Low"

df["Market_Potential"] = df["Amount in USD"].apply(market_potential)



#Create Competition_Level

high_competition = [
    "Food",
    "ECommerce",
    "FinTech",
    "Education",
    "Healthcare"
]

def competition(industry):
    if pd.isna(industry):
        return "Medium"

    industry = str(industry).lower()

    for item in high_competition:
        if item.lower() in industry:
            return "High"

    return "Medium"

df["Competition_Level"] = df["Industry Vertical"].apply(competition)



#Technology_Readiness

tech_industries = [
    "Technology",
    "AI",
    "Software",
    "SaaS",
    "FinTech"
]

def technology(industry):
    if pd.isna(industry):
        return "Medium"

    industry = str(industry).lower()

    for item in tech_industries:
        if item.lower() in industry:
            return "High"

    return "Medium"

df["Technology_Readiness"] = df["Industry Vertical"].apply(technology)

#Patent_Potential

patent_industries = [
    "Biotechnology",
    "Healthcare",
    "AI",
    "Technology"
]

def patent(industry):
    if pd.isna(industry):
        return "Medium"

    industry = str(industry).lower()

    for item in patent_industries:
        if item.lower() in industry:
            return "High"

    return "Low"

df["Patent_Potential"] = df["Industry Vertical"].apply(patent)

#Research_Contribution

research_fields = [
    "AI",
    "Healthcare",
    "Biotech",
    "Education"
]

def research(industry):
    if pd.isna(industry):
        return "Low"

    industry = str(industry).lower()

    for item in research_fields:
        if item.lower() in industry:
            return "High"

    return "Medium"

df["Research_Contribution"] = df["Industry Vertical"].apply(research)

#Risk_Level

def risk(row):
    if row["Competition_Level"] == "High":
        return "High"

    if row["Market_Potential"] == "Low":
        return "High"

    return "Medium"

df["Risk_Level"] = df.apply(risk, axis=1)

#Feasibility_Score

def feasibility(row):
    score = 40

    if row["Market_Potential"] == "High":
        score += 20
    elif row["Market_Potential"] == "Medium":
        score += 10

    if row["Technology_Readiness"] == "High":
        score += 15

    if row["Patent_Potential"] == "High":
        score += 10

    if row["Research_Contribution"] == "High":
        score += 10

    if row["Risk_Level"] == "High":
        score -= 10

    return min(max(score, 0), 100)

#Startup Guidance

def guidance(score):
    if score >= 80:
        return "Highly Recommended"

    if score >= 65:
        return "Moderately Feasible"

    return "High Risk"

df["Startup_Guidance"] = df[
    "Feasibility_Score"
].apply(guidance)

#Save Final Dataset

df.to_csv(
    "data/final_dataset.csv",
    index=False
)

print("Feature engineering completed.")
print(df.head())