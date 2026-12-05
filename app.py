
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import base64
from pathlib import Path
from tensorflow.keras.models import load_model


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(layout="centered")


# ==========================================
# 2. LOAD SAVED FILES
# ==========================================

BASE_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_files():

    model = load_model(
        BASE_DIR / "unwanted_calls_model.keras",
        compile=False
    )

    preprocess = joblib.load(
        BASE_DIR / "preprocess.pkl"
    )

    label_encoder = joblib.load(
        BASE_DIR / "label_encoder.pkl"
    )

    return model, preprocess, label_encoder


model, preprocess, label_encoder = load_files()


# ==========================================
# 3. GET DROPDOWN OPTIONS
# ==========================================

cat_transformer = preprocess.named_transformers_[
    "cat_transformer"
]

encoder = cat_transformer.named_steps[
    "One Hot Encoding"
]

cat_columns = list(
    preprocess.transformers_[0][2]
)

category_options = {
    column: [
        str(value)
        for value in categories
    ]
    for column, categories in zip(
        cat_columns,
        encoder.categories_
    )
}

form_options = category_options["Form"]

method_options = category_options["Method"]

call_type_options = category_options[
    "Type of Call or Messge"
]

state_options = category_options["State"]


# ==========================================
# 4. BACKGROUND IMAGE
# ==========================================

def set_background(image_file):

    image_path = BASE_DIR / image_file

    if image_path.exists():

        with open(image_path, "rb") as img:

            encoded = base64.b64encode(
                img.read()
            ).decode()

        st.markdown(
            f"""
            <style>

            .stApp {{

                background-image:
                    linear-gradient(
                        rgba(3, 12, 28, 0.48),
                        rgba(3, 12, 28, 0.62)
                    ),
                    url("data:image/png;base64,{encoded}");

                background-size: cover;
                background-position: center;
                background-attachment: fixed;

            }}

            </style>
            """,
            unsafe_allow_html=True
        )

    else:

        st.warning("Background image not found.")


set_background("background.png")


# ==========================================
# 5. CUSTOM CSS STYLING
# ==========================================

st.markdown(
    """
    <style>

    .block-container {
        max-width: 780px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    .main-title {
        text-align: center;
        font-size: 36px;
        font-weight: 800;
        color: white;
        margin-bottom: 20px;
    }

    /* Glass-style input form */

    div[data-testid="stForm"] {
        background: rgba(115, 140, 170, 0.32);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1px solid rgba(255, 255, 255, 0.35);
        border-radius: 22px;
        padding: 28px;
        box-shadow: 0 12px 35px rgba(0, 0, 0, 0.4);
    }

    h1, h2, h3, p, label {
        color: white !important;
    }

    div[data-testid="stWidgetLabel"] p {
        color: white !important;
        font-weight: 600;
    }

    /* Dropdown styling */

    div[data-baseweb="select"] > div {
        background-color: #202634;
        color: white;
        border-radius: 9px;
    }

    /* Input field styling */

    div[data-testid="stNumberInput"] input,
    div[data-testid="stTextInput"] input {
        background-color: #202634;
        color: white;
        border-radius: 9px;
    }

    /* Predict button */

    div[data-testid="stFormSubmitButton"] button {
        background: linear-gradient(90deg, #087ca7, #00a6c8);
        color: white;
        border: none;
        border-radius: 10px;
        font-size: 16px;
        font-weight: 700;
        width: 100%;
        height: 46px;
    }

    div[data-testid="stFormSubmitButton"] button:hover {
        background: #00b8d9;
        color: white;
    }

    /* Prediction result box */

    .prediction-result {
        background: #DDF4FF;
        color: #003B5C;
        border: 2px solid #38BDF8;
        border-radius: 12px;
        padding: 20px;
        font-size: 17px;
        font-weight: 700;
        margin-top: 10px;
        margin-bottom: 15px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ==========================================
# 6. APPLICATION TITLE
# ==========================================

st.markdown(
    """
    <div class="main-title">
        📞 CallGuard – Smart Call Protection
    </div>
    """,
    unsafe_allow_html=True
)


# ==========================================
# 7. INPUT FORM
# ==========================================

with st.form("prediction_form"):

    st.subheader("Enter Complaint Details")

    col1, col2 = st.columns(2, gap="medium")

    with col1:

        zip_code = st.number_input(
            "Zip",
            min_value=0,
            max_value=99999,
            value=61611,
            step=1
        )

        form = st.selectbox(
            "Form",
            options=form_options
        )

        method = st.selectbox(
            "Method",
            options=method_options
        )

    with col2:

        caller_id = st.text_input(
            "Caller ID Number",
            placeholder="e.g. 248-509-2600"
        )

        call_type = st.selectbox(
            "Type of Call or Message",
            options=call_type_options
        )

        state = st.selectbox(
            "State",
            options=state_options
        )

    submit = st.form_submit_button(
        "Predict the Call Type",
        use_container_width=True
    )


# ==========================================
# 8. ANN MODEL PREDICTION
# ==========================================

if submit:

    if not caller_id.strip():

        st.warning(
            "Please enter the Caller ID Number."
        )

    else:

        input_data = pd.DataFrame({

            "Zip": [zip_code],

            "Form": [form],

            "Method": [method],

            "Caller ID Number": [caller_id.strip()],

            "Type of Call or Messge": [call_type],

            "State": [state]

        })

        try:

            processed_data = preprocess.transform(
                input_data
            )

            if hasattr(processed_data, "toarray"):
                processed_data = processed_data.toarray()

            processed_data = np.asarray(
                processed_data,
                dtype=np.float32
            )

            prediction = model.predict(
                processed_data,
                verbose=0
            )

            predicted_class = int(
                np.argmax(prediction, axis=1)[0]
            )

            predicted_category = (
                label_encoder.inverse_transform(
                    [predicted_class]
                )[0]
            )

            st.divider()

            st.subheader("Prediction Result")

            st.markdown(
                f"""
                <div class="prediction-result">
                    Predicted Category: {predicted_category}
                </div>
                """,
                unsafe_allow_html=True
            )

        except Exception as e:

            st.error(
                f"Prediction Error: {e}"
            )
