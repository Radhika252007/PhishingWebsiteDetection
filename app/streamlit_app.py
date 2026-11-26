from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import urllib3


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import (
    EXCLUDED_FEATURES,
    MODEL_FEATURES,
    extract_features,
    fetch_page,
    normalize_url,
)
from src.prediction import interpret_prediction

MODEL_PATH = ROOT / "app" / "model.joblib"

st.set_page_config(page_title="Phishing URL Checker")
st.title("Phishing URL Checker")
st.write(
    "Enter a website URL. The app fetches its public HTML page and extracts "
    "the model features automatically. Redirects are evaluated using the "
    "submitted URL and the final page's HTML."
)
st.caption(
    "Only public web addresses are fetched. The page is not opened in a browser "
    "or allowed to run JavaScript."
)

if not MODEL_PATH.is_file():
    st.error(
        "The trained model is missing. From the project root, run "
        "`python -m src.train_model`, then restart the app."
    )
    st.stop()


@st.cache_resource
def load_model(path: str):
    artifact = joblib.load(path)
    if artifact.get("features") != list(MODEL_FEATURES):
        raise ValueError(
            "The saved model feature list does not match the current extractor. "
            "Retrain it with `python -m src.train_model`."
        )
    return artifact["model"]


try:
    model = load_model(str(MODEL_PATH))
except (OSError, ValueError, KeyError) as exc:
    st.error(f"Could not load the trained model: {exc}")
    st.stop()

with st.form("url_check_form"):
    submitted_url = st.text_input(
        "Website URL",
        placeholder="https://example.com",
        help="The app adds https:// if you omit the scheme.",
    )
    submitted = st.form_submit_button("Analyze URL", type="primary")

if submitted:
    try:
        with st.spinner("Fetching the page and extracting features..."):
            original_url = normalize_url(submitted_url)
            html, final_url, redirects, self_redirects = fetch_page(original_url)
            feature_values = extract_features(
                original_url,
                html,
                redirect_count=redirects,
                self_redirect_count=self_redirects,
            )
            input_frame = pd.DataFrame(
                [feature_values],
                columns=MODEL_FEATURES,
            )
            prediction = int(model.predict(input_frame)[0])
            probabilities = model.predict_proba(input_frame)[0]
            is_phishing, phishing_probability = interpret_prediction(
                prediction,
                model.classes_,
                probabilities,
            )
    except (ValueError, OSError, urllib3.exceptions.HTTPError) as exc:
        st.error(f"Could not analyze this URL: {exc}")
    else:
        st.caption(f"Submitted URL: {original_url}")
        if final_url != original_url:
            st.caption(f"Page after redirects: {final_url}")
        left, right = st.columns(2)
        left.metric("Model phishing score", f"{phishing_probability:.1%}")
        right.metric("Redirects followed", redirects)

        if is_phishing:
            st.error(
                "The model classifies this page as potentially phishing. "
                "Do not enter credentials or payment details."
            )
        else:
            st.success(
                "The model did not classify this page as phishing. "
                "This is not a guarantee that the site is safe."
            )

        with st.expander("Automatically extracted model features"):
            st.dataframe(
                pd.DataFrame(
                    {
                        "Feature": list(feature_values),
                        "Value": list(feature_values.values()),
                    }
                ),
                hide_index=True,
                use_container_width=True,
            )

with st.expander("Features not used by this model"):
    st.write(
        "These dataset fields are excluded because they cannot be reliably "
        "recreated from a URL and fetched page alone. In particular, "
        "`URLSimilarityIndex` was a near-direct indicator of the label in the "
        "training data."
    )
    st.write(", ".join(EXCLUDED_FEATURES))

st.warning(
    "This prototype uses heuristic feature extraction and a model trained on "
    "the project's dataset. Validate it on separately collected URLs before "
    "relying on its predictions."
)
