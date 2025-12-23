import streamlit as st
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Page title
st.set_page_config(page_title="Iris Flower Prediction", layout="centered")
st.title("🌸 Iris Flower Species Prediction")

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv("Iris_dataset.csv")

dataset = load_data()

# Features & target
X = dataset[["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]]
Y = dataset["Species"]

# Train-test split
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, train_size=0.8, random_state=42)

# Train model
@st.cache_resource
def train_model():
    model = LogisticRegression(max_iter=200)
    model.fit(X_train, Y_train)
    return model

model = train_model()

# Sidebar inputs
st.sidebar.header("Input Flower Measurements")

sepal_length = st.sidebar.slider("Sepal Length (cm)", 4.0, 8.0, 5.0)
sepal_width  = st.sidebar.slider("Sepal Width (cm)", 2.0, 4.5, 3.3)
petal_length = st.sidebar.slider("Petal Length (cm)", 1.0, 7.0, 1.4)
petal_width  = st.sidebar.slider("Petal Width (cm)", 0.1, 2.5, 0.2)

# Predict button
if st.sidebar.button("Predict Species"):
    input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    prediction = model.predict(input_data)[0]
    confidence = model.predict_proba(input_data).max()

    st.success(f"🌼 **Predicted Species:** {prediction}")
    st.info(f"📊 **Confidence:** {confidence:.2%}")

# Show dataset (optional)
with st.expander("📂 View Dataset"):
    st.dataframe(dataset)
