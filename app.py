"""Streamlit demo for the cat breed classifier.

Run:
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from src import config
from src.predict import predict_bytes


st.set_page_config(page_title="Cat Breed Classifier", page_icon="🐈", layout="wide")


@st.cache_resource
def _model_metadata() -> dict:
    path = config.MODELS_DIR / "model_metadata.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def main() -> None:
    st.title("🐈 Cat Breed Classification")
    st.caption(
        "Frozen MobileNetV2 features + a scikit-learn classifier. "
        "No network training or fine-tuning is used."
    )

    metadata = _model_metadata()
    with st.sidebar:
        st.header("Model")
        st.write(f"Classifier: **{metadata.get('classifier', 'not trained yet')}**")
        st.write(f"Input: {config.IMG_HEIGHT}×{config.IMG_WIDTH} RGB")
        st.write(f"Feature vector: {config.FEATURE_DIM} dimensions")
        st.write(f"Classes: {len(metadata.get('class_names', [])) or 'unknown'}")
        if metadata.get("test_metrics"):
            metrics = metadata["test_metrics"]
            st.metric("Test accuracy", f"{metrics['accuracy']:.1%}")
            st.metric("Test macro F1", f"{metrics['macro_f1']:.1%}")
        st.divider()
        st.warning(
            "Scores are relative confidence, not calibrated probabilities. "
            "The dataset mixes breeds with coat patterns, so some labels "
            "overlap by design."
        )

    uploaded = st.file_uploader(
        "Upload a cat photo",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
    )

    if uploaded is None:
        st.info("Upload a photo to get a prediction.")
        return

    image = Image.open(uploaded).convert("RGB")
    suffix = Path(uploaded.name).suffix.lower() or ".jpg"

    left, right = st.columns([1, 1])
    with left:
        st.image(image, caption=uploaded.name, use_container_width=True)

    with st.spinner("Extracting features and predicting…"):
        try:
            result = predict_bytes(uploaded.getvalue(), suffix=suffix, top_k=5)
        except Exception as exc:  # pragma: no cover - UI guard
            st.error(f"Prediction failed: {exc}")
            return

    with right:
        st.subheader("Prediction")
        st.success(f"**{result['predicted_breed']}**")
        st.metric("Relative confidence", f"{result['confidence']:.1%}")

        table = pd.DataFrame(result["top_k"])
        table.columns = ["Breed", "Score"]
        st.dataframe(table, hide_index=True, use_container_width=True)
        st.bar_chart(table.set_index("Breed")["Score"])

        st.caption(
            "The top-5 list is more informative than the single label because "
            "several dataset labels are visually related."
        )


if __name__ == "__main__":
    main()
