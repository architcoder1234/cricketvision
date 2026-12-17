"""CricketVision — Computer Vision Lab for Indian Cricket Player Face Identification."""

from __future__ import annotations

import base64
import csv
import hashlib
import html
import json
from io import BytesIO, StringIO
from pathlib import Path

import numpy as np
import cv2
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageDraw, ImageOps

import condition_testing
import dataset_gallery
import embedding_projection
import face_engine
import failure_logger
import validate_dataset


st.set_page_config(page_title="CricketVision — Face ID Lab", page_icon="🏏", layout="wide")
MAX_IMAGE_PIXELS = 16_000_000

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"
EMBEDDINGS_FILE = ROOT / "embeddings_train_only.npz"

PLAYER_INFO = {
    "virat_kohli": {"name": "Virat Kohli", "role": "Top-order Batter", "style": "Right-handed"},
    "rohit_sharma": {"name": "Rohit Sharma", "role": "Opening Batter", "style": "Right-handed"},
    "ms_dhoni": {"name": "MS Dhoni", "role": "Wicketkeeper-Batter", "style": "Right-handed"},
    "jasprit_bumrah": {"name": "Jasprit Bumrah", "role": "Fast Bowler", "style": "Right-arm fast"},
    "hardik_pandya": {"name": "Hardik Pandya", "role": "All-rounder", "style": "Right-handed · Medium-fast"},
}
PLAYERS = {key: info["name"] for key, info in PLAYER_INFO.items()}

CUSTOM_CSS = """
<style>
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; }
.stApp { background: #0B1120; }
.block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; }
.hero-box {
    position: relative;
    overflow: hidden;
    background: linear-gradient(125deg, #0F172A 0%, #064E3B 45%, #0F172A 100%);
    background-size: 220% 220%;
    animation: heroMesh 10s ease infinite;
    border: 1px solid rgba(34, 197, 94, 0.35);
    border-left: 4px solid #22C55E;
    border-radius: 12px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 12px 28px -10px rgba(34, 197, 94, 0.25);
}
.hero-box::before {
    content: "";
    position: absolute;
    inset: -40%;
    background-image:
        linear-gradient(rgba(34, 197, 94, 0.12) 1px, transparent 1px),
        linear-gradient(90deg, rgba(34, 197, 94, 0.12) 1px, transparent 1px);
    background-size: 28px 28px;
    transform: perspective(420px) rotateX(55deg);
    animation: gridDrift 12s linear infinite;
    pointer-events: none;
}
@keyframes heroMesh {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
@keyframes gridDrift {
    0% { background-position: 0 0; }
    100% { background-position: 0 56px; }
}
.hero-title { position: relative; font-size: 1.65rem; font-weight: 700; color: #F8FAFC; margin: 0 0 0.2rem 0; }
.hero-sub { position: relative; font-size: 0.92rem; color: #CBD5E1; margin: 0; }
.chip {
    display: inline-block; padding: 0.18rem 0.55rem; border-radius: 999px;
    font-size: 0.75rem; font-weight: 600; margin-right: 0.35rem;
}
.chip-green { background: rgba(34, 197, 94, 0.18); color: #4ADE80; }
.chip-red { background: rgba(239, 68, 68, 0.18); color: #F87171; }
.chip-slate { background: rgba(148, 163, 184, 0.14); color: #CBD5E1; }
.glass-card {
    background: #111827; border: 1px solid #1E293B; border-radius: 10px;
    padding: 0.9rem 1rem; margin-bottom: 0.75rem;
}
.sim-bar-bg { position: relative; background: #1E293B; border-radius: 999px; height: 9px; width: 100%; margin: 0.4rem 0 0.25rem 0; overflow: visible; }
.sim-bar-fill { height: 100%; border-radius: 999px; }
.sim-threshold-mark { position: absolute; top: -3px; width: 2px; height: 15px; background: #F8FAFC; }
.flip-wrap { perspective: 1100px; height: 300px; margin-bottom: 1rem; }
.flip-inner { position: relative; width: 100%; height: 100%; transform-style: preserve-3d; transition: transform 0.6s ease; }
.flip-wrap:hover .flip-inner { transform: rotateY(180deg); }
.flip-front, .flip-back {
    position: absolute; inset: 0; backface-visibility: hidden; -webkit-backface-visibility: hidden;
    border-radius: 12px; padding: 0.75rem; background: #111827; border: 1px solid #1E293B;
    display: flex; flex-direction: column; justify-content: space-between;
}
.flip-back { transform: rotateY(180deg); border-color: #22C55E; background: #0F172A; padding: 1.05rem; }
div[data-testid="stMetric"] { background: #111827; border: 1px solid #1E293B; border-radius: 10px; padding: 0.7rem 0.95rem; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def _img_to_base64(img: Image.Image, size: tuple[int, int] = (72, 72)) -> str:
    thumb = ImageOps.fit(img.convert("RGB"), size, method=Image.Resampling.LANCZOS)
    buf = BytesIO()
    thumb.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    hdr = "| " + " | ".join(headers) + " |"
    sep = "| " + " | ".join(["---"] * len(headers)) + " |"
    body = ["| " + " | ".join(str(cell) for cell in r) + " |" for r in rows]
    return "\n".join([hdr, sep, *body])


def _build_3d_embedding_figure(
    known_faces: dict[str, np.ndarray],
    query_faces: list[tuple[str, np.ndarray]] | None = None,
    animate_drop: bool = False,
) -> go.Figure:
    try:
        names, known_coords, q_coords, pca_rank = embedding_projection.project_embeddings_3d(
            known_faces, query_faces
        )
    except (ValueError, np.linalg.LinAlgError) as error:
        fig = go.Figure()
        fig.add_annotation(
            text=f"Could not build the embedding projection: {error}",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
            font=dict(color="#FBBF24", size=13),
        )
        fig.update_layout(
            height=400,
            margin=dict(l=0, r=0, t=28, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15, 23, 42, 0.55)",
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
        )
        return fig
    if not names:
        fig = go.Figure()
        fig.add_annotation(
            text=embedding_projection.projection_notice(0, 0) or "",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
            font=dict(color="#CBD5E1", size=13),
        )
        fig.update_layout(
            height=400,
            margin=dict(l=0, r=0, t=28, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15, 23, 42, 0.55)",
            font=dict(color="#CBD5E1"),
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
        )
        return fig

    known_trace = go.Scatter3d(
        x=known_coords[:, 0], y=known_coords[:, 1], z=known_coords[:, 2],
        mode="markers+text", text=[PLAYERS.get(n, n) for n in names],
        textposition="top center", name="Known Players",
        marker=dict(size=8, color="#22C55E"), textfont=dict(color="#E2E8F0", size=11),
    )

    if not query_faces or pca_rank == 0:
        fig = go.Figure(data=[known_trace])
    else:
        q_labels = [lbl for lbl, _ in query_faces]
        start_z = float(max(known_coords[:, 2].max(), q_coords[:, 2].max()) + 0.6)

        if animate_drop:
            init_q = go.Scatter3d(
                x=q_coords[:, 0], y=q_coords[:, 1], z=[start_z] * len(q_coords),
                mode="markers+text", text=q_labels,
                textposition="bottom center", name="Query Face(s)",
                marker=dict(size=10, color="#38BDF8", symbol="diamond"),
                textfont=dict(color="#38BDF8", size=12),
            )
            frames = []
            steps = 10
            for s in range(1, steps + 1):
                t = s / steps
                z_interp = start_z * (1.0 - t) + q_coords[:, 2] * t
                frames.append(
                    go.Frame(
                        data=[
                            known_trace,
                            go.Scatter3d(
                                x=q_coords[:, 0], y=q_coords[:, 1], z=z_interp,
                                mode="markers+text", text=q_labels,
                                textposition="bottom center", name="Query Face(s)",
                                marker=dict(size=10, color="#38BDF8", symbol="diamond"),
                                textfont=dict(color="#38BDF8", size=12),
                            ),
                        ],
                        name=f"f{s}",
                    )
                )
            fig = go.Figure(data=[known_trace, init_q], frames=frames)
            fig.update_layout(
                updatemenus=[{
                    "type": "buttons",
                    "showactive": False,
                    "x": 0.0,
                    "y": 1.12,
                    "buttons": [{
                        "label": "▶ Drop Query into Cluster",
                        "method": "animate",
                        "args": [None, {"frame": {"duration": 55, "redraw": True}, "fromcurrent": True, "transition": {"duration": 40}}],
                    }],
                }]
            )
        else:
            q_trace = go.Scatter3d(
                x=q_coords[:, 0], y=q_coords[:, 1], z=q_coords[:, 2],
                mode="markers+text", text=q_labels,
                textposition="bottom center", name="Query Face(s)",
                marker=dict(size=10, color="#38BDF8", symbol="diamond"),
                textfont=dict(color="#38BDF8", size=12),
            )
            fig = go.Figure(data=[known_trace, q_trace])

    fig.update_layout(
        height=400, margin=dict(l=0, r=0, t=28, b=0), paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#CBD5E1"),
        scene=dict(bgcolor="rgba(15, 23, 42, 0.55)"),
    )
    message = embedding_projection.projection_notice(len(names), pca_rank)
    if message:
        fig.add_annotation(
            text=message,
            x=0.5,
            y=1.08,
            xref="paper",
            yref="paper",
            showarrow=False,
            font=dict(color="#FBBF24", size=12),
        )
    return fig


def _build_top3_bar(top_matches: list[dict], threshold: float) -> go.Figure:
    """Horizontal bar chart comparing top-3 candidate similarities against the cutoff."""
    ordered = list(reversed(top_matches))
    labels = [PLAYERS.get(c["name"], c["name"]) for c in ordered]
    scores = [float(c["similarity"]) for c in ordered]
    colors = ["#22C55E" if s >= threshold else "#EF4444" for s in scores]
    fig = go.Figure(
        go.Bar(
            x=scores,
            y=labels,
            orientation="h",
            text=[f"{s:.3f}" for s in scores],
            textposition="auto",
            marker=dict(color=colors),
        )
    )
    fig.add_vline(x=threshold, line_dash="dash", line_color="#F8FAFC", annotation_text=f"Cutoff {threshold:.2f}")
    fig.update_layout(
        height=210,
        margin=dict(l=10, r=20, t=24, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.55)",
        font=dict(color="#CBD5E1"),
        xaxis=dict(range=[0, 1.0], title="Cosine Similarity"),
        yaxis=dict(title=""),
    )
    return fig


def _build_eval_metrics_chart(p_rows: list[dict]) -> go.Figure:
    """Grouped bar chart of per-player Precision, Recall, and F1 from evaluate_model.py."""
    players = [PLAYERS.get(r["player"], r["player"]) for r in p_rows]
    fig = go.Figure()
    for metric, color in (("precision", "#22C55E"), ("recall", "#38BDF8"), ("f1", "#A78BFA")):
        fig.add_trace(
            go.Bar(
                name=metric.title(),
                x=players,
                y=[float(r[metric]) for r in p_rows],
                marker_color=color,
            )
        )
    fig.update_layout(
        barmode="group",
        height=290,
        margin=dict(l=10, r=10, t=24, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.55)",
        font=dict(color="#CBD5E1"),
        yaxis=dict(range=[0, 1.1], title="Score"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return fig


def _build_radar_figure(embedding: np.ndarray, known_faces: dict[str, np.ndarray]) -> go.Figure:
    names = sorted(known_faces.keys())
    labels = [PLAYERS.get(n, n) for n in names]
    sims = [max(0.0, float(np.dot(known_faces[n], embedding))) for n in names]
    fig = go.Figure(
        data=go.Scatterpolar(
            r=sims + [sims[0]], theta=labels + [labels[0]],
            fill="toself", fillcolor="rgba(34, 197, 94, 0.22)",
            line=dict(color="#22C55E", width=2),
        )
    )
    fig.update_layout(
        height=310, margin=dict(l=40, r=40, t=24, b=24),
        paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#CBD5E1"),
        polar=dict(bgcolor="rgba(15, 23, 42, 0.55)", radialaxis=dict(visible=True, range=[0, 1])),
        showlegend=False,
    )
    return fig


def _build_top3_bar(top_matches: list[dict], threshold: float) -> go.Figure:
    """Horizontal bar chart comparing top-3 candidate similarities against the cutoff."""
    ordered = list(reversed(top_matches))
    labels = [PLAYERS.get(c["name"], c["name"]) for c in ordered]
    scores = [float(c["similarity"]) for c in ordered]
    colors = ["#22C55E" if s >= threshold else "#EF4444" for s in scores]
    fig = go.Figure(
        go.Bar(
            x=scores,
            y=labels,
            orientation="h",
            text=[f"{s:.3f}" for s in scores],
            textposition="auto",
            marker=dict(color=colors),
        )
    )
    fig.add_vline(x=threshold, line_dash="dash", line_color="#F8FAFC", annotation_text=f"Cutoff {threshold:.2f}")
    fig.update_layout(
        height=210,
        margin=dict(l=10, r=20, t=24, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.55)",
        font=dict(color="#CBD5E1"),
        xaxis=dict(range=[0, 1.0], title="Cosine Similarity"),
        yaxis=dict(title=""),
    )
    return fig


def _build_eval_metrics_chart(p_rows: list[dict]) -> go.Figure:
    """Grouped bar chart of per-player Precision, Recall, and F1 from evaluate_model.py."""
    players = [PLAYERS.get(r["player"], r["player"]) for r in p_rows]
    fig = go.Figure()
    for metric, color in (("precision", "#22C55E"), ("recall", "#38BDF8"), ("f1", "#A78BFA")):
        fig.add_trace(
            go.Bar(
                name=metric.title(),
                x=players,
                y=[float(r[metric]) for r in p_rows],
                marker_color=color,
            )
        )
    fig.update_layout(
        barmode="group",
        height=290,
        margin=dict(l=10, r=10, t=24, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.55)",
        font=dict(color="#CBD5E1"),
        yaxis=dict(range=[0, 1.1], title="Score"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return fig


@st.cache_resource(show_spinner=False)
def get_models_ready() -> bool:
    return face_engine.models_available()


def dataset_fingerprint() -> str:
    entries = []
    manifest_path = ROOT / "dataset_manifest.csv"
    if manifest_path.is_file():
        stat = manifest_path.stat()
        entries.append(f"manifest:{stat.st_size}:{stat.st_mtime_ns}")
    for path in sorted(DATASET_DIR.rglob("*")):
        if path.is_file() and path.suffix.lower() in face_engine.IMAGE_SUFFIXES:
            stat = path.stat()
            entries.append(f"{path.relative_to(DATASET_DIR)}:{stat.st_size}:{stat.st_mtime_ns}")
    return hashlib.sha256("|".join(entries).encode()).hexdigest()


@st.cache_data(show_spinner="Loading player gallery...")
def get_gallery(
    _dataset_key: str,
) -> tuple[dict[str, tuple[bytes, int, str]], list[str]]:
    return dataset_gallery.load_player_gallery(ROOT, PLAYER_INFO)


@st.cache_data(show_spinner="Loading face embeddings...")
def load_known_faces(_dataset_fingerprint: str) -> dict[str, np.ndarray]:
    if EMBEDDINGS_FILE.is_file():
        try:
            return face_engine.load_embeddings(EMBEDDINGS_FILE)
        except (OSError, ValueError):
            EMBEDDINGS_FILE.unlink(missing_ok=True)
    known = face_engine.build_embeddings_from_dataset(DATASET_DIR)
    if known:
        face_engine.save_embeddings(known, EMBEDDINGS_FILE)
    return known


if not get_models_ready():
    st.error("ONNX model files are missing. See `models/README.md` for download steps.")
    st.stop()

fp = dataset_fingerprint()
known_faces = load_known_faces(fp)
gallery, invalid_gallery_images = get_gallery(fp)

manifest_path = ROOT / "dataset_manifest.csv"
dataset_rows = []
dataset_manifest_error = None
if manifest_path.is_file():
    try:
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as file:
            dataset_rows = list(csv.DictReader(file))
    except (OSError, UnicodeError, csv.Error) as error:
        dataset_rows = []
        dataset_manifest_error = str(error)
train_rows = [
    r for r in dataset_rows
    if r.get("split", "").strip().lower() == "train"
    and (ROOT / r.get("image_path", "")).is_file()
]
test_rows = [
    r for r in dataset_rows
    if r.get("split", "").strip().lower() == "test"
    and (ROOT / r.get("image_path", "")).is_file()
]

unknown_manifest = ROOT / "evaluation_samples" / "manifest.csv"
unknown_rows = []
if unknown_manifest.is_file():
    with unknown_manifest.open("r", encoding="utf-8-sig", newline="") as file:
        unknown_rows = list(csv.DictReader(file))

if "cv_last_result" not in st.session_state:
    st.session_state.cv_last_result = None

NAV_PAGES = [
    "Live Analysis",
    "Live Webcam",
    "Similarity Explorer",
    "Player Gallery",
    "Dataset Lab",
    "Evaluation & Conditions",
    "Failure Analysis",
]

with st.sidebar:
    st.markdown("### CricketVision Lab")
    page = st.radio("Navigation", NAV_PAGES, index=0, label_visibility="collapsed")
    st.divider()
    similarity_threshold = st.slider(
        "Cosine similarity threshold",
        min_value=0.20,
        max_value=0.70,
        value=float(face_engine.MIN_COSINE_SIMILARITY),
        step=0.01,
    )
    st.caption(f"Registered: {len(known_faces)} players · {len(train_rows)} train refs")
    st.caption("Pretrained YuNet + SFace (CPU). Not trained from scratch.")

st.markdown(
    """
    <div class="hero-box">
      <div class="hero-title">CricketVision — Indian Cricket Player Face Identification</div>
      <p class="hero-sub">Pretrained OpenCV YuNet face detection, 128-D SFace embeddings, cosine matching with unknown-person rejection, and condition testing.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if page == "Live Analysis":
    if dataset_manifest_error:
        st.error(f"Could not read dataset_manifest.csv: {dataset_manifest_error}")
    if known_faces and len(known_faces) < len(PLAYER_INFO):
        missing_players = [
            PLAYER_INFO[player]["name"]
            for player in PLAYER_INFO
            if player not in known_faces
        ]
        st.warning(
            "The gallery is partial. Recognition uses only identities with valid train images: "
            + ", ".join(PLAYERS.get(player, player) for player in known_faces)
            + ". Missing: "
            + ", ".join(missing_players)
            + "."
        )
    sample_options: dict[str, Path] = {}
    for row in test_rows:
        full_path = ROOT / row.get("image_path", "")
        if full_path.is_file():
            sample_options[f"Test: {PLAYERS.get(row.get('player', ''), row.get('player', ''))} ({full_path.name})"] = full_path
    for row in unknown_rows:
        full_path = ROOT / row.get("image_path", "")
        if full_path.is_file():
            sample_options[f"Unknown sample ({full_path.name})"] = full_path

    sample_keys = ["None (use uploaded photo)"] + list(sample_options.keys())
    pending_pick = st.session_state.pop("cv_quick_pending", None)
    if pending_pick in sample_keys:
        st.session_state.cv_quick_sample = pending_pick
    elif "cv_quick_sample" not in st.session_state or st.session_state.cv_quick_sample not in sample_keys:
        st.session_state.cv_quick_sample = "None (use uploaded photo)"

    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        uploaded = st.file_uploader("Upload a photo (JPG or PNG)", type=["jpg", "jpeg", "png"])
    with c2:
        selected_sample = st.selectbox("Or pick a bundled test photo", sample_keys, key="cv_quick_sample")

    if sample_options:
        quick_picks = list(sample_options.keys())[:3]
        qcols = st.columns(len(quick_picks) + 1)
        for q_i, q_lbl in enumerate(quick_picks):
            short_lbl = q_lbl.split("(")[0].strip()
            if qcols[q_i].button(short_lbl, key=f"cv_qbtn_{q_i}", use_container_width=True):
                st.session_state.cv_quick_pending = q_lbl
                st.rerun()
        if qcols[-1].button("Reset", key="cv_qbtn_reset", use_container_width=True):
            st.session_state.cv_quick_pending = "None (use uploaded photo)"
            st.rerun()

    image_source = uploaded if uploaded is not None else (sample_options[selected_sample] if selected_sample != "None (use uploaded photo)" else None)

    if image_source is not None and known_faces:
        try:
            with Image.open(image_source) as src:
                if src.width * src.height > MAX_IMAGE_PIXELS:
                    raise ValueError("Image exceeds the 16 megapixel limit.")
                src.thumbnail((1400, 1400))
                image = src.convert("RGB")
            arr = np.asarray(image)
            with st.spinner("Detecting faces and comparing embeddings..."):
                detections = face_engine.detect_faces(arr)
                matches = face_engine.identify_faces(arr, known_faces, threshold=similarity_threshold)

            if not matches:
                st.warning("No faces detected. Try a clearer, front-facing photo.")
            else:
                preview = image.copy()
                draw = ImageDraw.Draw(preview)
                face_crops_pil: list[Image.Image] = []
                query_vectors: list[tuple[str, np.ndarray]] = []

                for idx, res in enumerate(matches, start=1):
                    x, y, w, h = res["box"]
                    pad = max(6, int(min(w, h) * 0.12))
                    crop = image.crop((max(0, x - pad), max(0, y - pad), min(image.width, x + w + pad), min(image.height, y + h + pad)))
                    face_crops_pil.append(crop)
                    name = res["name"]
                    label = PLAYERS.get(name, name) if name else "Unknown"
                    if idx - 1 < len(detections):
                        query_vectors.append((f"Face {idx} ({label})", detections[idx - 1].embedding))
                    color = "#22C55E" if name else "#EF4444"
                    draw.rectangle((x, y, x + w, y + h), outline=color, width=3)
                    draw.text((x + 4, max(0, y - 14)), f"#{idx} {label}", fill=color)

                st.session_state.cv_last_result = {
                    "matches": matches,
                    "crops": face_crops_pil,
                    "detections": detections,
                    "query_vectors": query_vectors,
                    "threshold": similarity_threshold,
                }

                r1, r2 = st.columns([3, 2], gap="large")
                with r1:
                    st.image(preview, caption=f"Detected {len(matches)} face(s)", use_column_width=True)
                with r2:
                    st.markdown("#### Match Results")
                    for idx, res in enumerate(matches, start=1):
                        name = res["name"]
                        sim = float(res["similarity"])
                        gap = sim - similarity_threshold
                        crop_b64 = _img_to_base64(face_crops_pil[idx - 1])
                        top_line = " · ".join(f"{PLAYERS.get(c['name'], c['name'])}: {c['similarity']:.3f}" for c in (res.get("top_matches") or []))
                        if name is None:
                            label, status, chip, bar_col = "Unknown", "Rejected", "chip-red", "#EF4444"
                            sub = f"Rejected: best similarity {sim:.3f} < cutoff {similarity_threshold:.3f}"
                        else:
                            info = PLAYER_INFO.get(name, {})
                            label, status, chip, bar_col = info.get("name", name), "Matched", "chip-green", "#22C55E"
                            sub = f"{info.get('role', '')} · {info.get('style', '')}"
                        warn = "<div style='color:#FBBF24; font-size:0.76rem; margin-top:4px;'>⚠ Borderline score near threshold — verify manually.</div>" if res.get("borderline") else ""
                        st.markdown(
                            f"""
                            <div class="glass-card">
                              <div style="display:flex; gap:0.8rem; align-items:center;">
                                <img src="data:image/jpeg;base64,{crop_b64}" style="width:56px; height:56px; border-radius:8px; object-fit:cover;" />
                                <div style="flex:1;">
                                  <div style="display:flex; justify-content:space-between;">
                                    <strong style="color:#F8FAFC;">Face {idx}: {html.escape(label)}</strong>
                                    <span class="chip {chip}">{status}</span>
                                  </div>
                                  <div style="color:#94A3B8; font-size:0.8rem;">{html.escape(sub)}</div>
                                  <div class="sim-bar-bg">
                                    <div class="sim-bar-fill" style="width:{max(0,min(100,sim*100)):.1f}%; background:{bar_col};"></div>
                                    <div class="sim-threshold-mark" style="left:{max(0,min(100,similarity_threshold*100)):.1f}%;"></div>
                                  </div>
                                  <div style="font-size:0.76rem; color:#CBD5E1;">Cosine sim: <b>{sim:.3f}</b> (not probability) · Gap: {gap:+.3f}</div>
                                  <div style="font-size:0.74rem; color:#94A3B8;">Top 3: {html.escape(top_line)}</div>
                                  {warn}
                                </div>
                              </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    if matches and (matches[0].get("top_matches") or []):
                        st.markdown("#### Confidence Breakdown (Face 1 Top-3 vs. Cutoff)")
                        st.plotly_chart(
                            _build_top3_bar(matches[0]["top_matches"], similarity_threshold),
                            use_container_width=True,
                        )
                st.markdown("#### Live 3D Embedding Space (Query Dropping into Cluster)")
                st.plotly_chart(
                    _build_3d_embedding_figure(known_faces, query_vectors, animate_drop=True),
                    use_container_width=True,
                )
        except (OSError, ValueError) as err:
            st.error(f"Could not process image: {err}")
    elif known_faces:
        g1, g2, g3, g4 = st.columns(4)
        g1.metric("Registered Players", len(known_faces))
        g2.metric("Train References", len(train_rows))
        g3.metric("Embedding Vector", "128-D SFace")
        g4.metric("Unknown Cutoff", f"{similarity_threshold:.2f}")
        st.caption("Upload a photo or click one of the bundled test buttons above to run YuNet face detection, SFace matching, and live query cluster projection.")
        st.markdown("#### Registered Gallery — 3D SFace Embedding Clusters (PCA Preview)")
        st.plotly_chart(
            _build_3d_embedding_figure(known_faces, animate_drop=False),
            use_container_width=True,
        )
    else:
        st.warning(
            "No valid player training images are available. Recognition is disabled; "
            "CricketVision will not guess player identities."
        )
        st.markdown(
            "To set up the gallery, add licensed, verified photos under `dataset/<player_id>/` "
            "for the five IDs: `virat_kohli`, `rohit_sharma`, `ms_dhoni`, `jasprit_bumrah`, "
            "and `hardik_pandya`. Add a `dataset_manifest.csv` row for each image with its "
            "relative path, player ID, source URL, creator, license, download date, and split. "
            "Provide at least one `train` and one `test` image per player; only train images "
            "are used to create recognition embeddings. Run `python validate_dataset.py`, then "
            "restart. The curated Commons downloader is optional; do not label unrelated or "
            "unverified images as a player."
        )

elif page == "Live Webcam":
    st.subheader("Live Webcam Identification")
    st.caption("Uses OpenCV VideoCapture(0) for real-time frames, or browser Camera Snapshot if no local camera is available.")
    run_cam = st.checkbox("Start Live OpenCV Webcam", value=False)
    if run_cam:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.warning("Could not open webcam (index 0). Try Camera Snapshot below or upload a photo in Live Analysis.")
            cap.release()
        else:
            frame_slot = st.empty()
            info_slot = st.empty()
            try:
                for _ in range(150):
                    ok, bgr = cap.read()
                    if not ok:
                        st.warning("Stopped reading webcam frames.")
                        break
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    matches = face_engine.identify_faces(rgb, known_faces, threshold=similarity_threshold)
                    drawn = face_engine.annotate_frame(rgb, matches, PLAYERS)
                    frame_slot.image(drawn, channels="RGB", use_column_width=True)
                    if matches:
                        top_txt = " · ".join(
                            f"{PLAYERS.get(c['name'], c['name'])}: {c['similarity']:.3f}"
                            for c in (matches[0].get("top_matches") or [])
                        )
                        info_slot.caption(f"Faces: {len(matches)} | Top 3 (Face 1): {top_txt}")
                    else:
                        info_slot.caption("No face detected in frame.")
            finally:
                cap.release()

    st.divider()
    snap = st.camera_input("Or take a single camera snapshot")
    if snap is not None and known_faces:
        with Image.open(snap) as simg:
            s_arr = np.asarray(simg.convert("RGB"))
        s_matches = face_engine.identify_faces(s_arr, known_faces, threshold=similarity_threshold)
        if not s_matches:
            st.warning("No face detected in snapshot.")
        else:
            drawn = face_engine.annotate_frame(s_arr, s_matches, PLAYERS)
            st.image(drawn, caption=f"Detected {len(s_matches)} face(s)", use_column_width=True)
            if s_matches[0].get("top_matches"):
                st.plotly_chart(_build_top3_bar(s_matches[0]["top_matches"], similarity_threshold), use_container_width=True)
            s_det = face_engine.detect_faces(s_arr)
            s_qv = [
                (f"Face {i} ({PLAYERS.get(r['name'], r['name']) if r['name'] else 'Unknown'})", s_det[i - 1].embedding)
                for i, r in enumerate(s_matches, start=1) if i - 1 < len(s_det)
            ]
            if s_qv:
                st.plotly_chart(_build_3d_embedding_figure(known_faces, s_qv, animate_drop=True), use_container_width=True)

elif page == "Similarity Explorer":
    st.subheader("Similarity Explorer & 3D Embedding Space")
    last = st.session_state.cv_last_result
    if not last:
        st.plotly_chart(_build_3d_embedding_figure(known_faces), use_container_width=True)
        st.info("Analyze an image in **Live Analysis** to drop query faces into this 3D space and compare crops.")
    else:
        matches = last["matches"]
        face_idx = st.selectbox("Select detected face", range(len(matches)), format_func=lambda i: f"Face {i + 1}")
        res = matches[face_idx]
        crop = last["crops"][face_idx]
        top_cands = res.get("top_matches") or []

        v1, v2 = st.columns(2, gap="large")
        with v1:
            st.markdown("#### 3D Face Embedding Space")
            st.plotly_chart(_build_3d_embedding_figure(known_faces, last["query_vectors"], animate_drop=True), use_container_width=True)
        with v2:
            st.markdown("#### 5-Player Similarity Radar")
            if face_idx < len(last["detections"]):
                st.plotly_chart(_build_radar_figure(last["detections"][face_idx].embedding, known_faces), use_container_width=True)

        cols = st.columns(1 + len(top_cands), gap="medium")
        with cols[0].container(border=True):
            st.image(crop, caption="Uploaded Face Crop", use_column_width=True)
            st.caption(f"Threshold: {last['threshold']:.3f}")
        for col, cand in zip(cols[1:], top_cands):
            key = cand["name"]
            with col.container(border=True):
                if key in gallery:
                    st.image(gallery[key][0], caption=f"{PLAYERS.get(key, key)}", use_column_width=True)
                st.metric("Cosine Sim", f"{cand['similarity']:.3f}")
        st.caption("Limitation: Cosine similarity compares 128-D SFace vectors geometrically; it is not a calibrated probability.")

elif page == "Player Gallery":
    st.subheader("Registered Player Gallery (3D Tilt Cards)")
    st.caption("Move your mouse across any player card for 3D tilt and dynamic shadow.")
    if not gallery:
        st.info(
            "No readable train-split reference images are available. Add or repair the dataset; "
            "the Dataset Lab lists missing and invalid files."
        )
    if invalid_gallery_images:
        st.warning("These train reference images were excluded from the gallery:")
        for invalid_image in invalid_gallery_images:
            st.caption(invalid_image)
    cards_html = []
    for pkey, (img_bytes, ref_count, display_name) in gallery.items():
        info = PLAYER_INFO.get(pkey, {})
        img_b64 = base64.b64encode(img_bytes).decode("ascii")
        cards_html.append(
            f"""
            <div class="tilt-card">
              <img src="data:image/jpeg;base64,{img_b64}" />
              <div class="name">{html.escape(display_name)}</div>
              <div class="role">{html.escape(info.get('role', ''))} · {html.escape(info.get('style', ''))}</div>
              <div class="refs">{ref_count} training ref{'s' if ref_count != 1 else ''}</div>
            </div>
            """
        )
    gallery_doc = f"""
    <style>
      body {{ margin: 0; background: transparent; font-family: sans-serif; }}
      .grid {{ display: grid; grid-template-columns: repeat({max(1, len(cards_html))}, minmax(0, 1fr)); gap: 14px; padding: 10px 4px 18px 4px; }}
      .tilt-card {{
        background: #111827; border: 1px solid #1E293B; border-radius: 12px; padding: 10px;
        color: #F8FAFC; transition: transform 0.15s ease-out, box-shadow 0.15s ease-out;
        transform-style: preserve-3d; box-shadow: 0 10px 20px rgba(0,0,0,0.45);
      }}
      .tilt-card img {{ width: 100%; height: 210px; object-fit: cover; border-radius: 8px; display: block; }}
      .name {{ font-weight: 700; font-size: 0.95rem; margin-top: 8px; }}
      .role {{ font-size: 0.76rem; color: #4ADE80; margin-top: 2px; }}
      .refs {{ font-size: 0.74rem; color: #94A3B8; margin-top: 4px; }}
    </style>
    <div class="grid">{''.join(cards_html)}</div>
    <script>
      document.querySelectorAll('.tilt-card').forEach(card => {{
        card.addEventListener('mousemove', e => {{
          const r = card.getBoundingClientRect();
          const x = (e.clientX - r.left) / r.width - 0.5;
          const y = (e.clientY - r.top) / r.height - 0.5;
          const rx = (-y * 16).toFixed(2);
          const ry = (x * 16).toFixed(2);
          const sx = (-x * 20).toFixed(1);
          const sy = (-y * 20 + 14).toFixed(1);
          card.style.transform = `perspective(750px) rotateX(${{rx}}deg) rotateY(${{ry}}deg) scale(1.03)`;
          card.style.boxShadow = `${{sx}}px ${{sy}}px 28px rgba(34, 197, 94, 0.25)`;
        }});
        card.addEventListener('mouseleave', () => {{
          card.style.transform = 'perspective(750px) rotateX(0deg) rotateY(0deg) scale(1)';
          card.style.boxShadow = '0 10px 20px rgba(0,0,0,0.45)';
        }});
      }});
    </script>
    """
    components.html(gallery_doc, height=340, scrolling=False)

elif page == "Dataset Lab":
    st.subheader("3D Embedding Space & Dataset Lab")
    if dataset_manifest_error:
        st.error(f"Could not read dataset_manifest.csv: {dataset_manifest_error}")
    if known_faces:
        st.plotly_chart(_build_3d_embedding_figure(known_faces), use_container_width=True)
    val = validate_dataset.validation_summary()
    if val["valid"]:
        st.success("Dataset validation passed: manifest provenance, readability, SHA-256 duplicates, and dHash near-duplicates are clean.")
    else:
        st.warning("Validation issues found:")
        for p in val["problems"]:
            st.caption(f"• {p}")

    m1, m2, m3 = st.columns(3)
    m1.metric("Train Images", len(train_rows))
    m2.metric("Test Images", len(test_rows))
    m3.metric("Unknown Samples", len(unknown_rows))

    table_rows = []
    for pkey, label in PLAYERS.items():
        tr = sum(1 for r in train_rows if r.get("player") == pkey)
        te = sum(1 for r in test_rows if r.get("player") == pkey)
        table_rows.append([label, str(tr), str(te), "Imbalanced" if tr < 2 else "Ready"])
    st.markdown(_md_table(["Player", "Train", "Test", "Balance Note"], table_rows))

    st.markdown("#### Inspect Manifest Images")
    inspect_player = st.selectbox("Filter by player", list(PLAYERS.keys()), format_func=lambda k: PLAYERS[k])
    p_rows = [r for r in dataset_rows if r.get("player") == inspect_player]
    if p_rows:
        p_cols = st.columns(len(p_rows))
        for col, row in zip(p_cols, p_rows):
            image_path = row.get("image_path", "").strip()
            if not image_path:
                col.error("Manifest row has no image path.")
                continue
            img_p = ROOT / image_path
            if img_p.is_file():
                try:
                    q = validate_dataset.inspect_image_quality(img_p)
                    q_txt = f"{q['width']}×{q['height']} · {q['quality_note']}"
                    col.image(
                        str(img_p),
                        caption=f"{row.get('split', 'unspecified')} · "
                        f"{row.get('license', 'license missing')} · {q_txt}",
                        use_column_width=True,
                    )
                except ValueError as error:
                    col.error(f"{img_p.name}: {error}")
            else:
                col.error(f"{image_path}: file is missing.")

elif page == "Evaluation & Conditions":
    st.subheader("Evaluation Metrics & Unknown Rejection")
    eval_json = ROOT / "reports" / "face_id_evaluation_summary.json"
    if eval_json.is_file():
        data = json.loads(eval_json.read_text(encoding="utf-8"))
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Test Images", data.get("test_images", 0))
        e2.metric("Accuracy (Smoke)", f"{data.get('accuracy', 0):.0%}")
        e3.metric("Unknown Rejection", f"{data.get('unknown_rejection_rate', 0):.0%}" if data.get("unknown_rejection_rate") is not None else "N/A")
        e4.metric("Threshold", f"{data.get('threshold', 0):.3f}")
        st.caption(data.get("limitations", ""))

    per_player_csv = ROOT / "reports" / "face_id_evaluation_per_player.csv"
    if per_player_csv.is_file():
        with per_player_csv.open("r", encoding="utf-8", newline="") as f:
            p_rows = list(csv.DictReader(f))
        if p_rows:
            st.markdown("#### Per-Player Metrics (Held-Out Smoke Check)")
            st.plotly_chart(_build_eval_metrics_chart(p_rows), use_container_width=True)
            hdrs = ["player", "test_images", "correct", "precision", "recall", "f1", "accuracy"]
            st.markdown(_md_table(hdrs, [[r[h] for h in hdrs] for r in p_rows]))

    st.divider()
    st.subheader("Unknown Person Rejection Test")
    if unknown_rows:
        unk_path = ROOT / unknown_rows[0]["image_path"]
        if unk_path.is_file() and known_faces:
            with Image.open(unk_path) as uimg:
                u_arr = np.asarray(uimg.convert("RGB"))
            u_matches = face_engine.identify_faces(u_arr, known_faces, threshold=similarity_threshold)
            if u_matches:
                u_res = u_matches[0]
                u_sim = float(u_res["similarity"])
                u_top = " · ".join(f"{PLAYERS.get(c['name'], c['name'])}: {c['similarity']:.3f}" for c in (u_res.get("top_matches") or []))
                u1, u2 = st.columns([1, 3])
                u1.image(str(unk_path), caption=unk_path.name, use_column_width=True)
                with u2:
                    if u_res["name"] is None:
                        st.success(f"Rejected as Unknown (best cosine similarity {u_sim:.3f} < threshold {similarity_threshold:.3f}).")
                    else:
                        st.error(f"False Match: predicted {PLAYERS.get(u_res['name'], u_res['name'])} ({u_sim:.3f} >= {similarity_threshold:.3f}).")
                    st.caption(f"Closest gallery candidates: {u_top}")
                    st.caption("Why rejected: Out-of-gallery faces must fall below the cosine similarity threshold to prevent forced false identifications.")

    st.divider()
    st.subheader("Image Condition Experiments (Real Held-Out Images)")
    st.caption("Applies controlled brightness, +15° rotation, Gaussian blur, and resolution downscaling to the held-out test set.")
    if st.button("Run Condition Experiments", type="primary"):
        with st.spinner("Running controlled condition tests..."):
            cond_rows = condition_testing.run_condition_experiments(known_faces, threshold=similarity_threshold)
        headers = ["Condition", "Test Images", "Faces Detected", "Correct Matches", "Accuracy", "Mean Similarity"]
        md_rows = [[str(r[h]) for h in headers] for r in cond_rows]
        st.markdown(_md_table(headers, md_rows))

elif page == "Failure Analysis":
    st.subheader("Failure & Uncertainty Log")
    with st.container(border=True):
        st.markdown("**Where this model struggles in practice**")
        st.write(
            "1. **Small gallery (1-2 training photos per player):** If a test photo has a very different age, beard, or expression (for example, Virat Kohli's held-out photo scored 0.391 against the 0.363 cutoff), similarity drops close to the threshold.\n"
            "2. **Side angles and partial occlusion:** YuNet + SFace work best on front-facing, unobstructed faces. Tilted heads, sunglasses, or helmets lower cosine similarity.\n"
            "3. **Low lighting and motion blur:** Dim or blurry frames reduce landmark alignment accuracy, which directly hurts the 128-D SFace embedding."
        )
    with st.form("failure_form"):
        img_name = st.text_input("Image filename or description", placeholder="e.g., side_profile_kohli.jpg")
        cat = st.selectbox("Failure category", failure_logger.FAILURE_CATEGORIES)
        c1, c2, c3 = st.columns(3)
        exp_lbl = c1.text_input("Expected identity", placeholder="e.g., Virat Kohli or Unknown")
        pred_lbl = c2.text_input("Predicted identity", placeholder="e.g., Unknown")
        sim_val = c3.number_input("Similarity score", min_value=-1.0, max_value=1.0, value=0.32, step=0.01)
        notes = st.text_area("Notes (lighting, angle, blur, etc.)", height=70)
        if st.form_submit_button("Log Failure Case"):
            if not img_name.strip() or not exp_lbl.strip() or not pred_lbl.strip():
                st.error("Image name, expected label, and predicted label are required.")
            else:
                failure_logger.log_failure(img_name, cat, exp_lbl, pred_lbl, float(sim_val), notes)
                st.success("Logged to SQLite failure analysis database.")

    logs = failure_logger.load_failures(limit=20)
    if logs:
        md = _md_table(
            ["Image", "Category", "Expected", "Predicted", "Sim", "Notes"],
            [[r["image_name"], r["category"], r["expected_label"], r["predicted_label"], f"{r['similarity']:.3f}" if r["similarity"] is not None else "—", r["notes"]] for r in logs],
        )
        st.markdown(md)
    else:
        st.info("No failure cases logged yet.")
