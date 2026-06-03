import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------
# PAGE CONFIG
# ---------------------------
st.set_page_config(page_title="Network Anomaly Detection", layout="wide")

st.title("🚀 Network Intrusion Detection System")
st.markdown("Advanced Unsupervised ML Interface with Evaluation & Explainability")

# ---------------------------
# SIDEBAR SETTINGS
# ---------------------------
st.sidebar.header("⚙️ Model Settings")

contamination = st.sidebar.slider("Contamination Rate", 0.01, 0.1, 0.03)
n_estimators = st.sidebar.slider("Number of Trees", 50, 300, 100)
sample_size = st.sidebar.number_input("Max Rows", 10000, 200000, 50000)

# ---------------------------
# LOAD DATA
# ---------------------------
@st.cache_data
def load_data(file):
    try:
        df = pd.read_csv(file, low_memory=False)
    except:
        df = pd.read_csv(file, encoding='latin1', low_memory=False)
    return df

# ---------------------------
# PREPROCESS
# ---------------------------
def preprocess(df):
    df.columns = df.columns.str.strip()

    label = None
    if 'Label' in df.columns:
        label = df['Label']
        df = df.drop(columns=['Label'])

    df = df.select_dtypes(include=[np.number])
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(df.mean(), inplace=True)

    return df, label

# ---------------------------
# FILE UPLOAD
# ---------------------------
uploaded_file = st.file_uploader("📂 Upload CSV File", type=["csv"])

if uploaded_file is not None:

    st.info("⏳ Loading file...")
    df_original = load_data(uploaded_file)
    st.success("✅ File Loaded")

    st.subheader("📊 Dataset Overview")
    st.write(df_original.shape)
    st.dataframe(df_original.head())

    # Sampling
    if len(df_original) > sample_size:
        df_original = df_original.sample(sample_size)
        st.warning(f"Using sample of {sample_size} rows")

    # Preprocess
    df, labels = preprocess(df_original)

    if df.shape[0] == 0:
        st.error("❌ No usable data")
        st.stop()

    st.write("After preprocessing:", df.shape)

    # Scaling
    scaler = StandardScaler()
    X = scaler.fit_transform(df)

    # Model
    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=42
    )
    model.fit(X)

    # Prediction
    pred = model.predict(X)
    pred = np.where(pred == -1, 1, 0)
    df['Anomaly'] = pred

    # ---------------------------
    # RESULTS
    # ---------------------------
    st.subheader("📈 Results")

    col1, col2 = st.columns(2)
    col1.metric("Normal", int((pred == 0).sum()))
    col2.metric("Anomalies", int((pred == 1).sum()))

    st.bar_chart(df['Anomaly'].value_counts())

    # ---------------------------
    # PCA GRAPH
    # ---------------------------
    st.subheader("📉 PCA Visualization")

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)

    fig, ax = plt.subplots()
    ax.scatter(X_pca[:, 0], X_pca[:, 1], c=pred)
    st.pyplot(fig)

    # ---------------------------
    # CONFUSION MATRIX + REPORT
    # ---------------------------
    if labels is not None:
        st.subheader("📊 Model Evaluation")

        y_true = labels.apply(lambda x: 1 if x != 'BENIGN' else 0)

        st.text(classification_report(y_true, pred))

        cm = confusion_matrix(y_true, pred)
        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt='d', ax=ax)
        st.pyplot(fig)

    # ---------------------------
    # FEATURE IMPORTANCE
    # ---------------------------
    st.subheader("📌 Feature Importance")

    importance = np.mean(np.abs(X), axis=0)
    imp_df = pd.DataFrame({
        'Feature': df.columns[:-1],
        'Importance': importance
    }).sort_values(by='Importance', ascending=False)

    st.bar_chart(imp_df.set_index('Feature').head(10))

    # ---------------------------
    # MANUAL INPUT
    # ---------------------------
    st.sidebar.subheader("🔍 Manual Prediction")

    input_data = []
    feature_names = df.columns[:-1]

    for col in feature_names[:10]:  # limit to first 10 features
        val = st.sidebar.number_input(col, value=0.0)
        input_data.append(val)

    if st.sidebar.button("Predict"):
        input_scaled = scaler.transform([input_data + [0]*(len(feature_names)-len(input_data))])
        result = model.predict(input_scaled)
        st.sidebar.success("🚨 Anomaly" if result[0] == -1 else "✅ Normal")

    # ---------------------------
    # ANOMALY TABLE
    # ---------------------------
    st.subheader("🚨 Detected Anomalies")
    st.dataframe(df[df['Anomaly'] == 1].head(50))

    # ---------------------------
    # DOWNLOAD
    # ---------------------------
    st.subheader("⬇️ Download")

    st.download_button("Download Full Data", df.to_csv(index=False), "full.csv")
    st.download_button("Download Anomalies", df[df['Anomaly'] == 1].to_csv(index=False), "anomalies.csv")

else:
    st.info("📂 Upload a dataset to begin")