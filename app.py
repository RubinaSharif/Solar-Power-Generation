
import streamlit as st
import pandas as pd
import joblib
from huggingface_hub import hf_hub_download

st.set_page_config(
    page_title="Solar Power Generation Prediction",
    page_icon="☀️",
    layout="centered"
)

st.markdown("""
<style>
.stApp {
    background: linear-gradient(180deg, #e3f4ff, #fff7dc, #e7f5df);
}

h1 {
    color: #073763;
    text-align: center;
}

h2, h3 {
    color: #087f45;
}

.stButton > button {
    background: linear-gradient(90deg, #f5a900, #ffcf35);
    color: #073763;
    font-weight: bold;
    border-radius: 12px;
    border: 2px solid #e39a00;
    width: 100%;
    height: 48px;
}

.stNumberInput label {
    color: #073763;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():

    model_path = hf_hub_download(
        repo_id="rsjRubina/solar-power-model",
        filename="final_random_forest_model.pkl"
    )

    return joblib.load(model_path)


st.title("☀️ Solar Power Generation Prediction")

st.markdown(
    "<h4 style='text-align:center;color:#087f8c;'>"
    "Machine Learning Based Prediction System</h4>",
    unsafe_allow_html=True
)

st.write(
    "Enter the five input features below to predict solar AC power generation."
)


with st.form("solar_prediction_form"):

    ambient_temp = st.number_input(
        "🌡️ Ambient Temperature (°C)",
        value=27.5
    )

    module_temp = st.number_input(
        "🌡️ Module Temperature (°C)",
        value=38.5
    )

    irradiation = st.number_input(
        "☀️ Irradiation",
        min_value=0.0,
        value=0.72
    )

    hour = st.number_input(
        "🕒 Hour (0–23)",
        min_value=0,
        max_value=23,
        value=12,
        step=1
    )

    day = st.number_input(
        "📅 Day (1–31)",
        min_value=1,
        max_value=31,
        value=20,
        step=1
    )

    submitted = st.form_submit_button(
        "☀️ Predict AC Power"
    )


if submitted:

    try:

        saved_model = load_model()

        input_data = pd.DataFrame([[
            ambient_temp,
            module_temp,
            irradiation,
            int(hour),
            int(day)
        ]], columns=saved_model["features"])

        prediction = saved_model["model"].predict(input_data)[0]

        st.success("Prediction Generated Successfully!")

        st.markdown(
            f"""
            <div style="
                background-color:#e1f7df;
                border:2px solid #269b50;
                border-radius:15px;
                padding:20px;
                text-align:center;
            ">
                <h3>Predicted AC_POWER</h3>
                <h1 style="color:#087f45;">{prediction:.2f}</h1>
            </div>
            """,
            unsafe_allow_html=True
        )

    except Exception as e:

        st.error(f"Prediction Error: {e}")


st.markdown("---")

st.markdown(
    "<p style='text-align:center;color:#075b45;'>"
    "☀️ Clean Energy | Machine Learning | A Greener Future"
    "</p>",
    unsafe_allow_html=True
)
