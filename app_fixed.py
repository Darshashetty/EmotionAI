import io
from typing import Optional, Tuple, Dict, Any

import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image


st.set_page_config(page_title="Emotion Based Recommendation", layout="centered")


# Minimal emotion -> recommendations mapping (normalized keys)
EMOTION_RECS = {
    "happy": {"songs": ["Pharrell Williams - Happy", "Walking on Sunshine"], "food": ["Ice cream", "Sushi"]},
    "sad": {"songs": ["Someone Like You", "Fix You"], "food": ["Mac and cheese", "Hot chocolate"]},
    "angry": {"songs": ["Numb", "Killing in the Name"], "food": ["Spicy curry", "BBQ ribs"]},
    "surprise": {"songs": ["Firework", "One More Time"], "food": ["Poke bowl", "Tapas"]},
    "fear": {"songs": ["bury a friend", "Creep"], "food": ["Warm tea", "Rice porridge"]},
    "disgust": {"songs": ["Hurt", "Schism"], "food": ["Salad", "Yogurt parfait"]},
    "neutral": {"songs": ["Come Away With Me", "Holocene"], "food": ["Grilled chicken", "Quinoa salad"]},
}


def recommend_for_emotion(emotion: str) -> Dict[str, Any]:
    key = (emotion or "").lower()
    return EMOTION_RECS.get(key, EMOTION_RECS["neutral"])


def analyze_emotion(pil_img: Image.Image) -> Optional[Tuple[str, Dict[str, float]]]:
    """Try optional detectors (DeepFace then FER). Return (dominant, emotions) or None."""
    img_rgb = np.array(pil_img.convert("RGB"))

    try:
        from deepface import DeepFace  # type: ignore
        resp = DeepFace.analyze(img_rgb, actions=["emotion"], enforce_detection=True)
        if isinstance(resp, list):
            resp = resp[0]
        emotions = resp.get("emotion", {}) or {}
        dominant = resp.get("dominant_emotion") or (max(emotions, key=emotions.get) if emotions else "neutral")
        return dominant, emotions
    except Exception:
        pass

    try:
        from fer import FER  # type: ignore
        detector = FER(mtcnn=True)
        results = detector.detect_emotions(img_rgb)
        if results:
            face = max(results, key=lambda r: max(r["emotions"].values()))
            emotions = face["emotions"]
            dominant = max(emotions, key=emotions.get)
            return dominant, emotions
        return None
    except Exception:
        pass

    return None


def make_youtube_search_link(q: str) -> str:
    return "https://www.youtube.com/results?search_query=" + q.replace(" ", "+")


st.title("Emotion Based Recommendations")
st.write("Upload a face image and get song + food recommendations based on the detected emotion.")


demo_mode = st.sidebar.checkbox("Demo mode (no external detectors)")
uploaded = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg"]) 

if uploaded is not None:
    try:
        image = Image.open(io.BytesIO(uploaded.read()))
    except Exception as e:
        st.error(f"Cannot open image: {e}")
        st.stop()

    col_img, col_info = st.columns([2, 1])
    with col_img:
        st.image(image, use_column_width=True, caption="Uploaded image")

    with col_info:
        if demo_mode:
            demo = st.selectbox("Simulate emotion", options=list(EMOTION_RECS.keys()))
            if st.button("Show Demo Recommendations"):
                emotion = demo
                emotions_dict = {k: (100.0 if k == demo else 0.0) for k in EMOTION_RECS.keys()}
        else:
            if st.button("Detect Emotion & Recommend"):
                with st.spinner("Analyzing image..."):
                    result = analyze_emotion(image)
                if result is None:
                    st.warning("No detector found or no face detected. Use Demo mode or install deepface/fer.")
                    emotion = "neutral"
                    emotions_dict = {}
                else:
                    emotion, emotions_dict = result
                    st.success(f"Detected: {emotion}")

    if 'emotions_dict' in locals() and emotions_dict:
        df = pd.DataFrame([{"emotion": k, "confidence": v} for k, v in emotions_dict.items()])
        st.table(df.sort_values("confidence", ascending=False).set_index("emotion"))

    if 'emotion' in locals():
        recs = recommend_for_emotion(emotion)
        st.markdown("### Recommendations")
        left, right = st.columns(2)
        with left:
            st.subheader("Songs")
            for s in recs["songs"]:
                st.markdown(f"- [{s}]({make_youtube_search_link(s)})")
        with right:
            st.subheader("Food")
            for f in recs["food"]:
                st.markdown(f"- {f}")

else:
    st.info("Upload an image to begin, or enable Demo mode in the sidebar for a quick preview.")
