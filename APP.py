
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay


kepler = pd.read_csv("Kepler_Project_Candidates_Yet_To_Be_Confirmed.csv")
tess = pd.read_csv("TESS_Project_Candidates_Yet_To_Be_Confirmed.csv")


kepler = kepler[kepler["koi_disposition"].isin(["CONFIRMED", "FALSE POSITIVE"])]

kepler["label"] = kepler["koi_disposition"].map({
    "CONFIRMED": 1,
    "FALSE POSITIVE": 0
})

kepler = kepler.replace([np.inf, -np.inf], np.nan)



kepler["signal_strength"] = np.log1p(kepler["koi_depth"])
kepler["log_period"] = np.log1p(kepler["koi_period"])
kepler["duration_ratio"] = kepler["koi_duration"] / (kepler["koi_period"] + 1e-5)
kepler["log_radius"] = np.log1p(kepler["koi_prad"])


kepler_features = [
    "signal_strength",
    "log_period",
    "duration_ratio",
    "log_radius"
]

X = kepler[kepler_features]
y = kepler["label"]

X = X.fillna(X.median())



scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)



kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cv_model = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    min_samples_split=5,
    class_weight="balanced",
    random_state=42
)

cv_scores = cross_val_score(
    cv_model,
    X_scaled,
    y,
    cv=kf,
    scoring="roc_auc"
)

print("\n===== CROSS-VALIDATION RESULTS =====")
print("ROC-AUC Scores:", cv_scores)
print("Mean ROC-AUC:", np.mean(cv_scores))
print("Std Dev:", np.std(cv_scores))


X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)



model = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    min_samples_split=5,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)



preds = model.predict(X_test)
probs = model.predict_proba(X_test)[:, 1]

print("\n===== MODEL PERFORMANCE (NO LEAKAGE) =====")
print("Accuracy:", accuracy_score(y_test, preds))
print("ROC-AUC:", roc_auc_score(y_test, probs))
print(classification_report(y_test, preds))



importances = model.feature_importances_

plt.figure()
plt.barh(kepler_features, importances)
plt.title("Feature Importance (No Leakage)")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig("feature_importance_clean.png")

print("Feature importance saved as feature_importance_clean.png")



tess.columns = tess.columns.str.strip()
tess = tess.replace([np.inf, -np.inf], np.nan)

tess["signal_strength"] = np.log1p(tess["Depth (ppm)"])
tess["log_period"] = np.log1p(tess["Period (days)"])
tess["duration_ratio"] = tess["Duration (hours)"] / (tess["Period (days)"] + 1e-5)
tess["log_radius"] = np.log1p(tess["Planet Radius (R_Earth)"])


X_tess = tess[kepler_features]
X_tess = X_tess.fillna(X_tess.median())



X_tess_scaled = scaler.transform(X_tess)


tess["planet_probability"] = model.predict_proba(X_tess_scaled)[:, 1]
tess["prediction"] = model.predict(X_tess_scaled)



top_candidates = tess.sort_values(by="planet_probability", ascending=False)

print("\n===== TOP TESS CANDIDATES (NO LEAKAGE) =====")
print(top_candidates[["TIC ID", "TOI", "planet_probability"]].head(10))


top_candidates.to_csv("tess_predictions_clean.csv", index=False)

print("\n✅ Clean predictions saved to tess_predictions_clean.csv")

ConfusionMatrixDisplay.from_predictions(y_test, preds)
plt.savefig("confusion_matrix.png")
plt.show()