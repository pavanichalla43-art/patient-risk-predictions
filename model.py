import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Load dataset
data = pd.read_csv("data.csv")

# Clean column names (removes extra spaces if any)
data.columns = data.columns.str.strip()

# Features and target
X = data.drop("disease", axis=1)
y = data["disease"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# Predict probabilities
probs = model.predict_proba(X_test)[:, 1]

# Risk category function
def risk_category(p):
    if p < 0.3:
        return "LOW"
    elif p < 0.7:
        return "MODERATE"
    else:
        return "HIGH"

# Display results
print("\n--- Patient Risk Predictions ---\n")

for i in range(len(probs)):
    print(f"Patient {i+1}")
    print(f"Risk Score: {round(probs[i], 2)}")
    print(f"Risk Level: {risk_category(probs[i])}")
    print()

# Feature importance
print("\n--- Feature Importance ---\n")
for feature, importance in zip(X.columns, model.feature_importances_):
    print(f"{feature}: {round(importance, 3)}")
