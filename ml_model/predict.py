# Loads the trained Decision Tree model and provides a prediction
# function that accepts a dictionary of patient features.

import joblib
import pandas as pd

# Load the pre-trained model from disk
model = joblib.load('model.pkl')

# Define the full list of features expected by the model
# (must match the columns produced after preprocessing and encoding)
features = [
    'age', 'trestbps', 'thalach', 'oldpeak',
    'sex_0', 'sex_1',
    'cp_0', 'cp_1', 'cp_2',
    'exang_0', 'exang_1',
    'restecg_0.0', 'restecg_1.0',
    'slope_1', 'slope_2',
    'ca_0', 'ca_1', 'ca_2', 'ca_3',
    'thal_2', 'thal_3'
]


def get_user_input(input: dict) -> pd.DataFrame:
    """
    Converts a patient input dictionary into a DataFrame row.
    Missing features are filled with 0 to ensure consistent shape.
    """
    data = {}
    for feature in features:
        data[feature] = input.get(feature, 0)  # Default to 0 if feature is absent
    return pd.DataFrame([data])


def predict(input: dict):
    """
    Predicts heart disease risk for a single patient.
    Returns 1 (disease) or 0 (no disease).
    """
    return model.predict(get_user_input(input))