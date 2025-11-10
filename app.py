import io
from typing import Optional, Tuple, Dict, Any
from streamlit.components.v1 import html as components_html

import streamlit as st
import numpy as np
import pandas as pd
import io
from typing import Optional, Tuple, Dict, Any

import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image


st.set_page_config(page_title="MoodDetect — Emotion Recommendations", layout="wide")


# Emotion -> recommendations mapping
EMOTION_RECS = {
	"happy": {
		"songs": [
			"Pharrell Williams - Happy",
			"Katrina & The Waves - Walking on Sunshine",
			"Justin Timberlake - Can't Stop the Feeling!",
		],
		"food": ["Ice cream", "Sushi", "Fresh fruit bowl"],
	},
	"sad": {
		"songs": [
			"Adele - Someone Like You",
			"Sam Smith - Stay With Me",
			"Coldplay - Fix You",
		],
		"food": ["Comfort soup", "Mac and cheese", "Hot chocolate"],
	},
	"angry": {
		"songs": [
			"Linkin Park - Numb",
			"Evanescence - Bring Me to Life",
			"Rage Against the Machine - Killing in the Name",
		],
		"food": ["Spicy curry", "BBQ ribs", "Loaded fries"],
	},
	"surprise": {
		"songs": [
			"Katy Perry - Firework",
			"Queen - Don't Stop Me Now",
			"Daft Punk - One More Time",
		],
		"food": ["Surprise box (assorted tapas)", "Savoury crepes", "Poke bowl"],
	},
	"fear": {
		"songs": [
			"Billie Eilish - bury a friend",
			"Radiohead - Creep",
			"Massive Attack - Teardrop",
		],
		"food": ["Comfort stew", "Warm tea", "Rice porridge"],
	},
	"disgust": {
		"songs": [
			"Nine Inch Nails - Hurt",
			"Tool - Schism",
			"PJ Harvey - Rid of Me",
		],
		"food": ["Refreshing salad", "Citrus ceviche", "Yogurt parfait"],
	},
	"neutral": {
		"songs": [
			"Norah Jones - Come Away With Me",
			"John Mayer - Slow Dancing in a Burning Room",
			"Bon Iver - Holocene",
		],
		"food": ["Grilled chicken", "Quinoa salad", "Roasted vegetables"],
	},
}


def recommend_for_emotion(emotion: str) -> Dict[str, Any]:
	"""Return recommendation dict for a given normalized emotion key."""
	key = (emotion or "").lower()
	return EMOTION_RECS.get(key, EMOTION_RECS["neutral"])


def analyze_emotion(pil_img: Image.Image, enforce_detection: bool = True) -> Optional[Tuple[str, Dict[str, float]]]:
	"""Analyze emotion using DeepFace (preferred) then FER. Returns (dominant, emotions) or None.

	enforce_detection controls DeepFace's strictness. Set False to allow predictions even when a face
	bounding box is not confidently found (may be noisy).
	"""
	img_rgb = np.array(pil_img.convert("RGB"))

	# Try DeepFace if available
	try:
		from deepface import DeepFace  # type: ignore

		resp = DeepFace.analyze(img_rgb, actions=["emotion"], enforce_detection=enforce_detection)
		if isinstance(resp, list):
			resp = resp[0]
		emotions = resp.get("emotion", {}) or {}
		dominant = resp.get("dominant_emotion") or (max(emotions, key=emotions.get) if emotions else "neutral")
		return dominant, emotions
	except Exception:
		# DeepFace not installed or analysis failed
		pass

	# Try FER as a fallback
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


def make_youtube_search_link(query: str) -> str:
	q = query.replace(" ", "+")
	return f"https://www.youtube.com/results?search_query={q}"


_CSS = '''
<style>
/* Theme variables */
:root { --accent-a:#ff6b6b; --accent-b:#7c5cff; --muted:#6c757d; --card:#ffffff; --bg1:#fff7f8; --bg2:#f4f7ff }
html, body { height:100%; }
body { background: linear-gradient(180deg, var(--bg2) 0%, #ffffff 100%); font-family: Inter, system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial; }

/* Header */
.site-header { display:flex; justify-content:space-between; align-items:center; padding:18px 36px; background:linear-gradient(90deg,var(--accent-b),#3aa0ff); color:white; border-radius:0 0 12px 12px; box-shadow: 0 8px 28px rgba(60,80,180,0.12); }
.brand { display:flex; align-items:center; gap:12px; }
.brand-logo { width:48px; height:48px; background:linear-gradient(135deg,var(--accent-a),var(--accent-b)); border-radius:12px; display:flex; align-items:center; justify-content:center; color:white; font-weight:800; font-size:18px }
.nav { display:flex; gap:18px; align-items:center }
.nav a { color: rgba(255,255,255,0.95); text-decoration:none; padding:8px 12px; border-radius:10px }
.nav a.active { background: rgba(255,255,255,0.14); font-weight:700 }

/* Hero */
.hero { padding:48px 12px 30px 12px; text-align:center }
.hero-title { font-size:48px; font-weight:900; color:#07133a; margin-bottom:8px }
.hero-sub { color:var(--muted); margin-bottom:20px }

/* Upload area */
.upload-card { background:linear-gradient(180deg, rgba(255,255,255,0.9), #ffffff); border-radius:16px; padding:28px; margin:0 auto; max-width:1200px; box-shadow: 0 18px 40px rgba(20,30,80,0.06); border:1px solid rgba(200,210,255,0.6) }
.upload-drop { min-height:280px; display:flex; align-items:center; justify-content:center; flex-direction:column; gap:12px }
.upload-cta { color:var(--muted); font-size:16px }
.use-camera { margin-top:14px; display:inline-block; padding:12px 18px; background:linear-gradient(90deg,var(--accent-a),var(--accent-b)); border-radius:10px; color:white; text-decoration:none }

.btn-primary { background: linear-gradient(90deg,var(--accent-b),#3aa0ff); color: white; padding:10px 16px; border-radius:12px; border:none; font-weight:700 }
.btn-secondary { background: transparent; border:1px solid rgba(60,80,180,0.08); padding:8px 12px; border-radius:10px }

/* Card layout for results */
.results { max-width:1200px; margin:18px auto }
.card { background:var(--card); border-radius:12px; padding:18px; box-shadow:0 12px 30px rgba(20,30,80,0.04) }

/* Colorful badges */
.badge { display:inline-block; padding:6px 10px; border-radius:999px; background:linear-gradient(90deg,#ffd7e0,#ffd9b3); color:#2b2142; font-weight:700; margin-right:8px }

/* Responsive */
@media (max-width: 760px) {
	.hero-title { font-size:32px }
	.upload-drop { min-height:180px }
	.site-header { padding:12px 16px }
	.brand-logo { width:40px; height:40px }
}

</style>
'''
st.markdown(f"{_CSS}", unsafe_allow_html=True)

# Top navigation / header like the design
header_html = '''
<div class="site-header">
	<div class="brand">
		<div class="brand-logo">MD</div>
		<div>
			<div style="font-weight:800">MoodDetect</div>
			<div style="font-size:12px;color:rgba(255,255,255,0.9)">AI-Powered Emotion Recognition</div>
		</div>
	</div>
	<div class="nav">
		<a class="active">Detector</a>
		<a href="#">Analytics</a>
	</div>
</div>
'''
st.markdown(header_html, unsafe_allow_html=True)

# Hero
st.markdown('<div class="hero">', unsafe_allow_html=True)
st.markdown('<div class="hero-title">Detect Your Emotion</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Upload a photo or use your camera to detect your current emotion and get personalized recommendations</div>', unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)


st.sidebar.title("Options & Info")
st.sidebar.write("Use Demo mode to simulate results without extra packages.")
demo_mode = st.sidebar.checkbox("Demo mode (no external detectors)")
relax_detection = st.sidebar.checkbox("Relax strict face detection (may return noisy results)", value=False)
st.sidebar.markdown("---")
st.sidebar.subheader("Quick steps")
st.sidebar.info("1) Upload an image\n2) (Optional) Toggle Demo mode or Relax detection\n3) Click the action button to analyze or simulate")
st.sidebar.markdown("---")
# removed autoplay note per user request; keep sidebar concise


# Large upload card and camera input (responsive)
st.markdown('<div class="upload-card">', unsafe_allow_html=True)
col1, col2 = st.columns([2, 1])
with col1:
	st.markdown('<div class="upload-drop">', unsafe_allow_html=True)
	st.markdown('<svg width="64" height="64" fill="none" xmlns="http://www.w3.org/2000/svg"><path d="M32 6v34" stroke="#2f6bff" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/><path d="M20 18l12-12 12 12" stroke="#2f6bff" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/></svg>', unsafe_allow_html=True)
	st.markdown('<div style="font-weight:700; font-size:18px">Upload Your Photo</div>', unsafe_allow_html=True)
	st.markdown('<div class="upload-cta">Click to select an image or drag and drop a photo here</div>', unsafe_allow_html=True)
	st.markdown('<div class="small">JPG, PNG (Max 8MB)</div>', unsafe_allow_html=True)
	# Provide an accessible label but hide it visually
	uploaded = st.file_uploader(label='Upload your photo', type=["png", "jpg", "jpeg"], key='big_uploader', label_visibility='collapsed')

	# Camera input option
	cam = st.camera_input("Or take a photo with your camera")

	# Resolve which image to use: camera takes precedence if present
	image = None
	if cam is not None:
		try:
			image = Image.open(io.BytesIO(cam.read()))
		except Exception:
			image = None
	elif uploaded is not None:
		try:
			image = Image.open(io.BytesIO(uploaded.read()))
		except Exception:
			image = None

	st.markdown('</div>', unsafe_allow_html=True)
with col2:
	st.markdown('<div style="padding:8px">', unsafe_allow_html=True)
	st.markdown('''<div style="font-weight:700">Quick Tips</div>
				   <div class="small">Use a clear, front-facing photo with good lighting for best results.</div>''', unsafe_allow_html=True)
	st.markdown('<div style="height:12px"></div>', unsafe_allow_html=True)
	analyze_btn = st.button('Detect Emotion & Recommend')
	st.markdown('</div>', unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)

if image is not None and (analyze_btn or demo_mode):
	# Show uploaded image full-width in a result card
	st.markdown('<div class="results">', unsafe_allow_html=True)
	st.image(image, caption="Input image", use_column_width=True)

	if demo_mode:
		demo_emotion = st.selectbox("Simulate emotion", options=list(EMOTION_RECS.keys()), index=0)
		if st.button("Show Demo Recommendations", key='demo_show'):
			emotion = demo_emotion
			emotions_dict = {k: (100.0 if k == emotion else 0.0) for k in EMOTION_RECS.keys()}
			st.success(f"Simulated: {emotion.capitalize()}")
			st.metric("Detected emotion", emotion.capitalize())
	else:
		if analyze_btn:
			with st.spinner("Running detector..."):
				result = analyze_emotion(image, enforce_detection=not relax_detection)
			if result is None:
				st.warning("No detector found or no face detected. Use Demo mode or relax detection in the sidebar.")
				emotion = "neutral"
				emotions_dict = {}
			else:
				emotion, emotions_dict = result
				st.success(f"Detected: {emotion.capitalize()}")
				st.metric("Detected emotion", emotion.capitalize())

	if 'emotions_dict' in locals() and emotions_dict:
		st.markdown("**Emotion confidences**")
		probs = pd.DataFrame([{"emotion": k, "confidence": v} for k, v in emotions_dict.items()])
		st.table(probs.sort_values("confidence", ascending=False).set_index("emotion"))

	st.markdown("---")
	if 'emotion' in locals():
		recs = recommend_for_emotion(emotion)
		st.markdown("### Recommendations")
		c1, c2 = st.columns([1.2, 1])
		with c1:
			st.subheader("Top songs")
			top_songs = recs.get("songs", [])[:3]
			for i, s in enumerate(top_songs, start=1):
				st.markdown(f"{i}. [{s}]({make_youtube_search_link(s)})")

			if top_songs:
				query = top_songs[0]
				q = query.replace(' ', '+')

				unmute_key = f"unmute_{q}"
				if unmute_key not in st.session_state:
					st.session_state[unmute_key] = False

				mute_param = 0 if st.session_state[unmute_key] else 1
				autoplay_param = 1
				iframe_src = f"https://www.youtube.com/embed?listType=search&list={q}&autoplay={autoplay_param}&mute={mute_param}&rel=0"
				iframe = f"<iframe width=100% height=260 src=\"{iframe_src}\" title=\"Preview\" frameborder=0 allow=\"accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; autoplay\" allowfullscreen></iframe>"
				st.markdown("**Preview**", unsafe_allow_html=True)
				components_html(iframe, height=280)

				col_a, col_b = st.columns([1, 2])
				with col_a:
					if st.button("Play with sound"):
						st.session_state[unmute_key] = True
						st.experimental_rerun()
				with col_b:
					st.markdown(f"<a class='btn-link' href='{make_youtube_search_link(top_songs[0])}' target='_blank'>Open in YouTube (best if you want sound)</a>", unsafe_allow_html=True)

		with c2:
			st.subheader("Foods")
			for f in recs["food"]:
				st.markdown(f"- {f}")
else:
	st.info("Please upload an image or use your camera to begin. Enable Demo mode to simulate results without installation.")

