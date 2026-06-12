import streamlit as st
import pandas as pd
import pickle

# -------------------------
# Page Configuration
# -------------------------
st.set_page_config(
    page_title="Car Class Prediction",
    page_icon="🚗",
    layout="wide"
)

# -------------------------
# Custom CSS
# -------------------------
st.markdown("""
<style>
.main {
    padding-top: 1rem;
}
.stButton>button {
    width: 100%;
    background-color: #0068c9;
    color: white;
    font-size: 18px;
    border-radius: 10px;
    height: 3em;
}
.prediction-box {
    padding: 25px;
    border-radius: 15px;
    background: linear-gradient(135deg,#1e3c72,#2a5298);
    color: white;
    text-align: center;
    box-shadow: 0 4px 15px rgba(0,0,0,0.3);
}
</style>
""", unsafe_allow_html=True)

# -------------------------
# Load Model
# -------------------------
@st.cache_resource
def load_model():
    with open("car_decision_tree.pkl", "rb") as f:
        model = pickle.load(f)
    return model

model = load_model()
from sklearn.preprocessing import OrdinalEncoder

categories = [
    ['vhigh','high','med','low'],
    ['vhigh','high','med','low'],
    ['2','3','4','5more'],
    ['2','4','more'],
    ['small','med','big'],
    ['low','med','high']
]

enc = OrdinalEncoder(categories=categories, dtype=int)

enc.fit(pd.DataFrame([
    ['vhigh','vhigh','2','2','small','low']
]))

class_names = {
    0: "acc",
    1: "good",
    2: "unacc",
    3: "vgood"
}

# -------------------------
# Header
# -------------------------
st.title("🚗 Car Evaluation Class Predictor")
st.markdown(
    "Predict the **Car Acceptability Class** using a trained Decision Tree Model."
)

# -------------------------
# Sidebar Inputs
# -------------------------
st.sidebar.header("Enter Car Details")

buying = st.sidebar.selectbox(
    "Buying Price",
    ["low", "med", "high", "vhigh"]
)

maintenance = st.sidebar.selectbox(
    "Maintenance Cost",
    ["low", "med", "high", "vhigh"]
)

doors = st.sidebar.selectbox(
    "Number of Doors",
    ["2", "3", "4", "5more"]
)

persons = st.sidebar.selectbox(
    "Capacity",
    ["2", "4", "more"]
)

lug_boot = st.sidebar.selectbox(
    "Luggage Boot Size",
    ["small", "med", "big"]
)

safety = st.sidebar.selectbox(
    "Safety Level",
    ["low", "med", "high"]
)

# -------------------------
# Main Content
# -------------------------
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Selected Features")

    input_df = pd.DataFrame({
        "buying": [buying],
        "maintenance": [maintenance],
        "doors": [doors],
        "persons": [persons],
        "lug_boot": [lug_boot],
        "safety": [safety]
    })

    st.dataframe(input_df, use_container_width=True)

with col2:
    st.subheader("Prediction")

    if st.button("Predict Car Class"):

        input_encoded = enc.transform(input_df)

        prediction_num = model.predict(input_encoded)[0]
        prediction = class_names[prediction_num]

        st.markdown(
            f"""
            <div class="prediction-box">
                <h2>Predicted Class</h2>
                <h1 style="color:white;">{prediction}</h1>
            </div>
            """,
            unsafe_allow_html=True
        )

        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(input_encoded)[0]

            prob_df = pd.DataFrame({
            "Class": ["acc", "good", "unacc", "vgood"],
            "Probability": probs
            })

            st.dataframe(prob_df, use_container_width=True)