import pandas as pd
import pickle

from sklearn.ensemble import RandomForestClassifier

# Load Dataset

data = pd.read_csv(
    "disease_data.csv"
)

# Features

X = data[
    [
        "fever",
        "cough",
        "headache",
        "fatigue",
        "sore_throat",
        "body_pain",
        "nausea",
        "vomiting",
        "skin_rash",
        "breathlessness"
    ]
]

# Target

y = data["disease"]

# Model

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(
    X,
    y
)

# Save Model

pickle.dump(
    model,
    open(
        "model.pkl",
        "wb"
    )
)

print(
    "✅ Model trained successfully"
)