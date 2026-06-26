def normalize_features(features):

    # Competition Level
    if features["Competition_Level"] == "Low":
        features["Competition_Level"] = "Medium"

    if features["Competition_Level"] == "Moderate":
        features["Competition_Level"] = "Medium"

    # Technology
    if features["Technology_Readiness"] == "Low":
        features["Technology_Readiness"] = "Medium"

    # Research
    if features["Research_Contribution"] == "Low":
        features["Research_Contribution"] = "Medium"

    if features["Research_Contribution"] == "None":
        features["Research_Contribution"] = "Medium"

    # Risk
    if features["Risk_Level"] == "Low":
        features["Risk_Level"] = "Medium"

    return features