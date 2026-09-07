# ============================================================
# NETWORK TRAFFIC ANOMALY DETECTION
# CICIDS2017 + ISOLATION FOREST
# ===========================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

print("Libraries imported successfully!")


file_path = "/content/CICIDS2017.csv"

df = pd.read_csv(file_path, low_memory=False)

print("\nDataset loaded successfully!")
print("Dataset shape:", df.shape)

print("\nFirst 5 rows:")
display(df.head())



df.columns = df.columns.str.strip()

print("\nColumns:")
print(df.columns.tolist())



if 'label_num' not in df.columns:
    raise ValueError(
        "label_num column not found in dataset. "
        "Please check your dataset column names."
    )

print("\nLabel column found successfully!")


y_true = df['label_num'].values

print("\nActual label distribution:")
print(pd.Series(y_true).value_counts())


X_df = df.drop(columns=['label_num'], errors='ignore').copy()

# Keep only numerical columns
X_df = X_df.select_dtypes(include=[np.number])

print("\nNumber of numerical features:", X_df.shape[1])




# Replace infinity with NaN
X_df.replace([np.inf, -np.inf], np.nan, inplace=True)

# Replace missing values with column mean
X_df.fillna(X_df.mean(numeric_only=True), inplace=True)

# If any columns still contain missing values
X_df.fillna(0, inplace=True)

print("Missing and infinite values handled successfully!")



# PCA needs at least 2 features.
# If the dataset contains only one numerical feature,
# create a second feature.

if X_df.shape[1] < 2:

    first_col = X_df.columns[0]

    X_df['dummy_feature'] = (
        X_df[first_col] * 0.1 + 1
    )

    print("\nOnly one feature found.")
    print("Dummy feature added for PCA visualization.")




X_df = X_df.astype(np.float64)

print("\nFinal feature shape:", X_df.shape)




scaler = StandardScaler()

X = scaler.fit_transform(X_df)

print("\nFeature scaling completed!")



model = IsolationForest(
    n_estimators=100,
    contamination=0.03,
    random_state=42
)

print("\nTraining Isolation Forest model...")

pred = model.fit_predict(X)

print("Model training completed!")




# Isolation Forest:
# -1 = Anomaly
#  1 = Normal

# Convert:
#  1 = Anomaly
#  0 = Normal

y_pred = np.where(pred == -1, 1, 0)



print("\nPredicted label distribution:")

prediction_counts = pd.Series(y_pred).value_counts()

print(prediction_counts)

print("\n0 = Normal")
print("1 = Anomaly")




accuracy = accuracy_score(y_true, y_pred) * 100

precision = precision_score(
    y_true,
    y_pred,
    zero_division=0
) * 100

recall = recall_score(
    y_true,
    y_pred,
    zero_division=0
) * 100

f1 = f1_score(
    y_true,
    y_pred,
    zero_division=0
) * 100



print("\n======================================")
print(" MODEL PERFORMANCE")
print("======================================")

print("Accuracy :", round(accuracy, 2), "%")
print("Precision:", round(precision, 2), "%")
print("Recall   :", round(recall, 2), "%")
print("F1-score :", round(f1, 2), "%")




metrics_df = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score"
    ],
    "Percentage": [
        round(accuracy, 2),
        round(precision, 2),
        round(recall, 2),
        round(f1, 2)
    ]
})

print("\nPerformance Metrics Table:")
display(metrics_df)



cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
)

print("\nConfusion Matrix:")
print(cm)

plt.figure(figsize=(7, 5))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Normal", "Anomaly"]
)

disp.plot()

plt.title("Confusion Matrix - Network Anomaly Detection")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.savefig(
    "/content/confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()



print("\nPerforming PCA...")

# Reduce features to 2 dimensions
pca = PCA(n_components=2)

X_pca = pca.fit_transform(X)

print("PCA completed!")
print(
    "Explained variance ratio:",
    pca.explained_variance_ratio_
)




plt.figure(figsize=(9, 6))

# Normal traffic
normal = y_pred == 0

# Anomaly traffic
anomaly = y_pred == 1

plt.scatter(
    X_pca[normal, 0],
    X_pca[normal, 1],
    s=10,
    label="Normal"
)

plt.scatter(
    X_pca[anomaly, 0],
    X_pca[anomaly, 1],
    s=10,
    label="Anomaly"
)

plt.title(
    "PCA Visualization of Network Traffic Anomalies"
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.legend()

plt.savefig(
    "/content/pca_anomaly_visualization.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-score"
]

values = [
    accuracy,
    precision,
    recall,
    f1
]

plt.figure(figsize=(8, 5))

plt.bar(metrics, values)

plt.title(
    "Performance Metrics of the Proposed Model"
)

plt.xlabel("Metrics")
plt.ylabel("Percentage")

plt.ylim(0, 100)

# Add values above bars
for i, value in enumerate(values):

    plt.text(
        i,
        value + 1,
        f"{value:.2f}%",
        ha="center"
    )

plt.savefig(
    "/content/performance_metrics_graph.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()




joblib.dump(
    model,
    "/content/isolation_forest_model.pkl"
)

print("\nIsolation Forest model saved!")



joblib.dump(
    scaler,
    "/content/scaler.pkl"
)

print("Scaler saved!")



joblib.dump(
    pca,
    "/content/pca_model.pkl"
)

print("PCA model saved!")



results_df = X_df.copy()

results_df["Actual_Label"] = y_true

results_df["Predicted_Label"] = y_pred

results_df["Prediction"] = np.where(
    y_pred == 1,
    "Anomaly",
    "Normal"
)

results_df.to_csv(
    "/content/network_anomaly_predictions.csv",
    index=False
)

print("Prediction results saved!")




print("\n======================================")
print(" PROJECT COMPLETED SUCCESSFULLY")
print("======================================")

print("\nGenerated Files:")

print("1. isolation_forest_model.pkl")
print("2. scaler.pkl")
print("3. pca_model.pkl")
print("4. confusion_matrix.png")
print("5. pca_anomaly_visualization.png")
print("6. performance_metrics_graph.png")
print("7. network_anomaly_predictions.csv")

print("\nFinal Performance:")
print("Accuracy :", round(accuracy, 2), "%")
print("Precision:", round(precision, 2), "%")
print("Recall   :", round(recall, 2), "%")
print("F1-score :", round(f1, 2), "%")

print("\nNetwork Traffic Anomaly Detection completed!")