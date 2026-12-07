
from __future__ import annotations

import io
import os
import csv
import time
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from prometheus_metrics import counter, histogram

# --------------------------------------------------
# PROMETHEUS METRICS
# --------------------------------------------------

IMAGE_DETECTIONS = counter("traffic_intelligence_image_detections_total")
VIDEO_DETECTIONS = counter("traffic_intelligence_video_detections_total")
TOTAL_SIGNS_DETECTED = counter("traffic_intelligence_signs_detected_total")
SIGNS_BY_CLASS = counter("traffic_intelligence_signs_by_class_total")
INFERENCE_TIME = histogram("traffic_intelligence_inference_seconds")
PREDICTION_FAILURES = counter("traffic_intelligence_prediction_failures_total")
APPLICATION_ERRORS = counter("traffic_intelligence_application_errors_total")

# --------------------------------------------------
# EXISTING PROJECT IMPORTS
# --------------------------------------------------

from PIL import Image
from ultralytics import YOLO
from lineage_tracker import start_run, complete_run, fail_run

APP_DIR = Path(__file__).resolve().parent
configured_model_path = os.getenv("MODEL_PATH")
if configured_model_path:
    MODEL_PATH = Path(configured_model_path).expanduser()
    if not MODEL_PATH.is_absolute():
        MODEL_PATH = APP_DIR / MODEL_PATH
else:
    model_candidates = (APP_DIR / "best.pt", APP_DIR / "models" / "best.pt")
    MODEL_PATH = next((path for path in model_candidates if path.is_file()), model_candidates[0])
REPORT_DIR = APP_DIR / "reports"
REPORT_DIR.mkdir(exist_ok=True)

st.set_page_config(
    page_title="LUMEN | Traffic Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)
# ---------------------------- Visual system ----------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
:root { --bg:#080d14; --panel:#101925; --panel2:#121f2c; --line:#243342; --muted:#8da0b3; --text:#e9f1f7; --cyan:#54e3d2; --lime:#b7f36b; }
html, body, [class*="css"] { font-family:'Manrope',sans-serif; }
.stApp { background: radial-gradient(circle at 78% 0%, #142b35 0, #080d14 38%); color:var(--text); }
[data-testid="stHeader"] { background:rgba(8,13,20,.86); }
[data-testid="stSidebar"] { background:#0b131d; border-right:1px solid var(--line); }
.block-container { padding-top:1.5rem; max-width:1500px; }
.hero { padding:1.5rem 1.7rem; border:1px solid #28404c; border-radius:22px; background:linear-gradient(115deg,rgba(19,43,53,.96),rgba(14,24,36,.96)); margin-bottom:1.2rem; position:relative; overflow:hidden; }
.hero:after { content:'◈'; position:absolute; right:28px; top:-40px; font-size:190px; color:rgba(84,227,210,.07); }
.eyebrow { color:var(--cyan); font-family:'DM Mono',monospace; letter-spacing:2px; font-size:11px; text-transform:uppercase; }
.hero h1 { color:#f4fbff; font-size:32px; font-weight:800; margin:.35rem 0 .25rem; letter-spacing:-1.2px; }
.hero p { color:#a8bac7; margin:0; font-size:14px; }
.metric { background:linear-gradient(145deg,#142332,#0e1722); border:1px solid #263a4a; padding:17px 18px; border-radius:17px; min-height:112px; }
.metric-label { color:#91a5b6; font-size:11px; letter-spacing:1.2px; text-transform:uppercase; }
.metric-value { color:#f4fbff; font-size:30px; font-weight:800; margin-top:7px; letter-spacing:-1px; }
.metric-foot { color:#6f899c; font-size:11px; margin-top:2px; }
.section-title { color:#eaf4f9; font-size:17px; font-weight:800; margin:1.0rem 0 .7rem; }
.panel { background:rgba(16,25,37,.92); border:1px solid #263747; border-radius:18px; padding:16px; }
.pill { display:inline-block; border:1px solid #31505a; color:#9df3e6; background:#102a31; border-radius:30px; padding:5px 10px; font-size:11px; font-family:'DM Mono',monospace; }
.small-muted { color:#8da0b3; font-size:12px; }
div[data-testid="stButton"] button { border-radius:11px; border:1px solid #31515b; background:linear-gradient(110deg,#17434a,#17323e); color:#eafffc; font-weight:700; }
div[data-testid="stButton"] button:hover { border-color:#54e3d2; color:white; }
.stDownloadButton button { border-radius:10px; }
[data-testid="stFileUploader"] { background:#101925; border:1px dashed #355062; border-radius:14px; padding:10px; }
[data-testid="stDataFrame"] { border:1px solid #263747; border-radius:12px; }
hr { border-color:#263747; }
footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)

# ---------------------------- Model ----------------------------
@st.cache_resource(show_spinner="Loading your trained YOLOv8 Small model…")
def load_model(model_path: str):
    return YOLO(model_path)

if not MODEL_PATH.is_file():
    st.error("Model file best.pt was not found.")
    st.write("Place it beside app.py, in models/best.pt, or set the MODEL_PATH environment variable.")
    st.stop()

try:
    model = load_model(str(MODEL_PATH))
except Exception as exc:
    PREDICTION_FAILURES.labels(source="startup").inc()
    APPLICATION_ERRORS.labels(component="model_load").inc()
    st.error(f"Could not load best.pt: {exc}")
    st.stop()

CLASS_NAMES = model.names

# ---------------------------- Shared session data ----------------------------
def init_state():
    defaults = {
        "history": [], "live_active": False, "live_source": 0,
        "live_conf": 0.35, "last_live_error": "", "image_result": None,
        "video_result": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_state()


def normalize_label(label: str) -> str:
    return str(label).strip().lower().replace("_", " ")


def count_classes(boxes) -> tuple[int, int, int, list[dict]]:
    reflective = non_reflective = 0
    rows = []
    if boxes is None:
        return 0, 0, 0, rows
    for box in boxes:
        class_id = int(box.cls[0].item())
        confidence = float(box.conf[0].item())
        label = CLASS_NAMES.get(class_id, str(class_id)) if isinstance(CLASS_NAMES, dict) else CLASS_NAMES[class_id]
        key = normalize_label(label)
        if "non" in key and "reflect" in key:
            non_reflective += 1
        elif "reflect" in key:
            reflective += 1
        xyxy = [round(float(v), 1) for v in box.xyxy[0].tolist()]
        rows.append({"Class": label, "Confidence (%)": round(confidence * 100, 2),
                     "X1": xyxy[0], "Y1": xyxy[1], "X2": xyxy[2], "Y2": xyxy[3]})
    return reflective, non_reflective, reflective + non_reflective, rows


def record_rows(rows, source: str):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for row in rows:
        st.session_state.history.append({"Timestamp": now, "Source": source, **row})
    st.session_state.history = st.session_state.history[-5000:]


def metric_card(label: str, value: str, foot: str = ""):
    st.markdown(f'<div class="metric"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-foot">{foot}</div></div>', unsafe_allow_html=True)


def render_kpis(reflective: int, non_reflective: int, total: int, avg_conf: float, fps: Optional[float] = None):
    cols = st.columns(4 if fps is None else 5)
    items = [("TOTAL DETECTIONS", str(total), "Objects in current frame / image"),
             ("REFLECTIVE", str(reflective), "Class 1 · trained label"),
             ("NON-REFLECTIVE", str(non_reflective), "Class 0 · trained label"),
             ("AVG. CONFIDENCE", f"{avg_conf:.1f}%", "Mean confidence of detections")]
    if fps is not None:
        items.append(("PROCESSING RATE", f"{fps:.1f}", "Frames processed per second"))
    for col, item in zip(cols, items):
        with col:
            metric_card(*item)


def annotated_rgb(result):
    return cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB)


def make_csv_bytes(rows: list[dict]) -> bytes:
    if not rows:
        return b"Timestamp,Source,Class,Confidence (%),X1,Y1,X2,Y2\n"
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig")

# ---------------------------- Camera worker ----------------------------
class CameraWorker:
    """Local-machine webcam worker. It runs only while the user starts the camera."""
    def __init__(self):
        self.lock = threading.Lock()
        self.thread = None
        self.stop_event = threading.Event()
        self.frame = None
        self.stats = {"reflective": 0, "non_reflective": 0, "total": 0, "avg_conf": 0.0, "fps": 0.0}
        self.rows = []
        self.error = ""
        self.running = False
        self.camera_index = 0
        self.conf = 0.35

    def start(self, camera_index: int, conf: float):
        if self.running:
            return
        self.camera_index = camera_index
        self.conf = conf
        self.error = ""
        self.stop_event.clear()
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        self.running = False

    def _run(self):
        cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
        if not cap.isOpened():
            self.error = "Camera could not be opened. Check Windows camera permission or try camera index 1."
            PREDICTION_FAILURES.labels(source="live").inc()
            APPLICATION_ERRORS.labels(component="camera").inc()
            self.running = False
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
        cap.set(cv2.CAP_PROP_FPS, 20)
        last = time.time()
        fps_smooth = 0.0
        try:
            while not self.stop_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    self.error = "Camera opened, but no frame was received."
                    break
                h, w = frame.shape[:2]
                if w > 960:
                    frame = cv2.resize(frame, (960, int(h * 960 / w)))
                infer_started = time.perf_counter()
                result = model.predict(frame, conf=self.conf, imgsz=640, verbose=False)[0]
                INFERENCE_TIME.labels(source="live").observe(time.perf_counter() - infer_started)
                ref, nonref, total, rows = count_classes(result.boxes)
                TOTAL_SIGNS_DETECTED.labels(source="live").inc(total)
                SIGNS_BY_CLASS.labels(class_name="Reflective", source="live").inc(ref)
                SIGNS_BY_CLASS.labels(class_name="Non-Reflective", source="live").inc(nonref)
                confs = [r["Confidence (%)"] for r in rows]
                now = time.time()
                instant_fps = 1.0 / max(now - last, 1e-6)
                fps_smooth = instant_fps if fps_smooth == 0 else (0.8 * fps_smooth + 0.2 * instant_fps)
                last = now
                with self.lock:
                    self.frame = annotated_rgb(result)
                    self.stats = {"reflective": ref, "non_reflective": nonref, "total": total,
                                  "avg_conf": float(np.mean(confs)) if confs else 0.0, "fps": fps_smooth}
                    self.rows = rows
        except Exception as exc:
            self.error = str(exc)
            PREDICTION_FAILURES.labels(source="live").inc()
            APPLICATION_ERRORS.labels(component="camera").inc()
        finally:
            cap.release()
            self.running = False

    def snapshot(self):
        with self.lock:
            frame = None if self.frame is None else self.frame.copy()
            return frame, dict(self.stats), list(self.rows), self.error


@st.cache_resource
def get_camera_worker():
    return CameraWorker()

camera = get_camera_worker()

# ---------------------------- Sidebar ----------------------------
with st.sidebar:
    st.markdown('<div class="eyebrow">LUMEN / COMPUTER VISION</div>', unsafe_allow_html=True)
    st.markdown("## Traffic Intelligence")
    st.markdown('<span class="pill">YOLOv8 SMALL · LOCAL INFERENCE</span>', unsafe_allow_html=True)
    st.divider()
    page = st.radio(
        "WORKSPACE",
        ["Live Monitor", "Image Analysis", "Video Analysis", "Analytics & Reports", "About"],
        label_visibility="visible",
    )
    st.divider()
    st.markdown("**MODEL STATUS**")
    st.markdown("🟢 Loaded · `best.pt`")
    st.caption("Classes: Non Reflective · Reflective")
    st.markdown("**INFERENCE SETTINGS**")
    conf = st.slider("Confidence threshold", 0.10, 0.95, 0.25, 0.05, key="global_conf")
    st.caption("Higher threshold reduces low-confidence detections.")
    st.divider()
    st.caption("LUMEN Traffic Intelligence · Local prototype")

# ---------------------------- Header ----------------------------
st.markdown('''<div class="hero"><div class="eyebrow">VISION OPERATIONS CENTER · 01</div><h1>Traffic Intelligence, in real time.</h1><p>Reflective and non-reflective object detection powered by your trained YOLOv8 Small model.</p></div>''', unsafe_allow_html=True)

# ---------------------------- Live Monitor ----------------------------
if page == "Live Monitor":
    top = st.columns([3, 1])
    with top[0]:
        st.markdown('<div class="section-title">Live camera monitor</div>', unsafe_allow_html=True)
        st.markdown('<div class="small-muted">Uses a camera connected to the computer running this Streamlit app.</div>', unsafe_allow_html=True)
    with top[1]:
        camera_index = st.selectbox("Camera", [0, 1, 2], index=0, help="Try 1 if your default camera is unavailable.")
    actions = st.columns([1, 1, 4])
    with actions[0]:
        if st.button("▶ Start live", use_container_width=True, type="primary"):
            camera.start(int(camera_index), float(conf))
            st.session_state.live_active = True
    with actions[1]:
        if st.button("■ Stop", use_container_width=True):
            camera.stop()
            st.session_state.live_active = False
    if camera.error:
        st.warning(camera.error)
    frame, stats, rows, err = camera.snapshot()
    if frame is not None:
        st.image(frame, channels="RGB", use_container_width=True)
        render_kpis(stats["reflective"], stats["non_reflective"], stats["total"], stats["avg_conf"], stats["fps"])
        if rows:
            with st.expander("Current-frame detections", expanded=False):
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.markdown('<div class="panel" style="text-align:center;padding:55px 20px"><div style="font-size:42px;color:#54e3d2">◉</div><h3 style="color:#e9f1f7">Camera standby</h3><p style="color:#8da0b3">Press <b>Start live</b> to begin local webcam inference. Your video is processed on this computer.</p></div>', unsafe_allow_html=True)
        render_kpis(0, 0, 0, 0.0, 0.0)
    if camera.running:
        @st.fragment(run_every=0.4)
        def live_refresh():
            f, s, r, e = camera.snapshot()
            if f is not None:
                st.image(f, channels="RGB", use_container_width=True)
                render_kpis(s["reflective"], s["non_reflective"], s["total"], s["avg_conf"], s["fps"])
                if r:
                    st.caption("Latest frame detections")
                    st.dataframe(pd.DataFrame(r), use_container_width=True, hide_index=True)
            if e:
                st.error(e)
        live_refresh()
    st.info("For real-time use, run this app on the same computer as the webcam. A hosted cloud deployment cannot directly access your laptop's camera through OpenCV.")

# ---------------------------- Image Analysis ----------------------------

elif page == "Image Analysis":
    st.markdown(
        '<div class="section-title">Image inspection</div>',
        unsafe_allow_html=True
    )

    uploaded = st.file_uploader(
        "Drop a road / traffic image",
        type=["jpg", "jpeg", "png", "bmp"],
        key="image_upload"
    )

    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**SOURCE IMAGE**")
            st.image(image, use_container_width=True)

        # Start OpenLineage tracking
        run_id = start_run(
            "yolo-image-detection",
            inputs=[
                f"uploads/images/{uploaded.name}",
                "models/best.pt"
            ]
        )

        try:
            with st.spinner("Running YOLOv8 inference…"):
                image_np = np.array(image)

                inference_start = time.perf_counter()

                result = model.predict(
                    image_np,
                    conf=conf,
                    imgsz=640,
                    verbose=False
                )[0]

                inference_duration = (
                    time.perf_counter() - inference_start
                )

            # Complete lineage tracking
            complete_run(
                "yolo-image-detection",
                run_id,
                outputs=[
                    f"reports/image-detection/{uploaded.name}"
                ]
            )

        except Exception:
            fail_run("yolo-image-detection", run_id)
            PREDICTION_FAILURES.labels(source="image").inc()
            APPLICATION_ERRORS.labels(component="image_detection").inc()
            raise

        ref, nonref, total, rows = count_classes(result.boxes)

        # Update Prometheus metrics
        IMAGE_DETECTIONS.labels(source="upload").inc()
        TOTAL_SIGNS_DETECTED.labels(source="image").inc(total)
        SIGNS_BY_CLASS.labels(class_name="Reflective", source="image").inc(ref)
        SIGNS_BY_CLASS.labels(class_name="Non-Reflective", source="image").inc(nonref)
        INFERENCE_TIME.labels(source="image").observe(inference_duration)

        avg = (
            float(np.mean([r["Confidence (%)"] for r in rows]))
            if rows else 0.0
        )

        output = annotated_rgb(result)

        with col2:
            st.markdown("**ANNOTATED OUTPUT**")
            st.image(output, use_container_width=True)

            st.download_button(
                "↓ Download annotated image",
                cv2.imencode(
                    ".jpg",
                    cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
                )[1].tobytes(),
                "lumen_detection.jpg",
                "image/jpeg",
                use_container_width=True
            )

        render_kpis(ref, nonref, total, avg)

        if rows:
            df = pd.DataFrame(rows)

            st.markdown(
                '<div class="section-title">Detection details</div>',
                unsafe_allow_html=True
            )

            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )

            record_rows(rows, uploaded.name)

            st.download_button(
                "↓ Export image report (CSV)",
                make_csv_bytes([
                    {
                        "Timestamp": datetime.now().isoformat(
                            timespec="seconds"
                        ),
                        "Source": uploaded.name,
                        **r
                    }
                    for r in rows
                ]),
                "lumen_image_report.csv",
                "text/csv"
            )
        else:
            st.info(
                "No objects passed the selected confidence threshold. "
                "Try lowering the threshold."
            )

# ---------------------------- Video Analysis ----------------------------

elif page == "Video Analysis":

    st.markdown(
        '<div class="section-title">Video batch analysis</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Upload a recorded traffic clip. The model processes frames "
        "and creates an annotated MP4 plus a detection CSV."
    )

    video = st.file_uploader(
        "Upload video",
        type=["mp4", "avi", "mov", "mkv"],
        key="video_upload"
    )

    frame_stride = st.select_slider(
        "Analyze every Nth frame",
        options=[1, 2, 3, 5, 10],
        value=2
    )

    if video and st.button("▶ Analyze video", type="primary"):

        timestamp = int(time.time())
        suffix = Path(video.name).suffix or ".mp4"

        temp_in = REPORT_DIR / f"input_{timestamp}{suffix}"
        temp_out = REPORT_DIR / f"annotated_{timestamp}.mp4"
        temp_csv = REPORT_DIR / f"detections_{timestamp}.csv"

        temp_in.write_bytes(video.getbuffer())

        run_id = start_run(
            "yolo-video-detection",
            inputs=[
                f"uploads/videos/{video.name}",
                "models/best.pt"
            ]
        )

        cap = None
        writer = None
        frame_no = 0
        all_rows = []
        inference_total = 0.0

        totals = {
            "Reflective": 0,
            "Non Reflective": 0
        }

        csv_bytes = None

        try:
            cap = cv2.VideoCapture(str(temp_in))

            if not cap.isOpened():
                raise RuntimeError("Unable to open uploaded video.")

            fps_in = cap.get(cv2.CAP_PROP_FPS) or 20.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            writer = cv2.VideoWriter(
                str(temp_out),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps_in,
                (width, height)
            )

            if not writer.isOpened():
                raise RuntimeError("Unable to create annotated video.")

            progress = st.progress(
                0.0,
                text="Preparing video…"
            )

            preview = st.empty()

            while True:
                ok, frame = cap.read()

                if not ok:
                    break

                frame_no += 1

                if (frame_no - 1) % int(frame_stride) == 0:

                    infer_started = time.perf_counter()

                    res = model.predict(
                        frame,
                        conf=conf,
                        imgsz=640,
                        verbose=False
                    )[0]

                    inference_duration = (
                        time.perf_counter() - infer_started
                    )

                    inference_total += inference_duration
                    INFERENCE_TIME.labels(source="video").observe(inference_duration)

                    ref, nonref, _, rows = count_classes(res.boxes)

                    totals["Reflective"] += ref
                    totals["Non Reflective"] += nonref

                    for row in rows:
                        all_rows.append({
                            "Frame": frame_no,
                            **row
                        })

                    frame = res.plot()

                    preview.image(
                        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                        channels="RGB",
                        use_container_width=True
                    )

                writer.write(frame)

                if total_frames > 0 and frame_no % 5 == 0:
                    progress.progress(
                        min(frame_no / total_frames, 1.0),
                        text=(
                            f"Processing frame {frame_no:,} "
                            f"of {total_frames:,}"
                        )
                    )

            progress.progress(
                1.0,
                text="Analysis complete"
            )

            cap.release()
            writer.release()

            cap = None
            writer = None

            if all_rows:
                csv_bytes = (
                    pd.DataFrame(all_rows)
                    .to_csv(index=False)
                    .encode("utf-8-sig")
                )

                temp_csv.write_bytes(csv_bytes)

                record_rows(all_rows, video.name)

            output_datasets = [
                f"reports/video-detection/{temp_out.name}"
            ]

            if csv_bytes is not None:
                output_datasets.append(
                    f"reports/video-detection/{temp_csv.name}"
                )

            complete_run(
                "yolo-video-detection",
                run_id,
                outputs=output_datasets
            )

            # Update Prometheus metrics after successful processing
            VIDEO_DETECTIONS.labels(source="upload").inc()

            video_total = totals["Reflective"] + totals["Non Reflective"]
            TOTAL_SIGNS_DETECTED.labels(source="video").inc(video_total)
            SIGNS_BY_CLASS.labels(class_name="Reflective", source="video").inc(totals["Reflective"])
            SIGNS_BY_CLASS.labels(class_name="Non-Reflective", source="video").inc(totals["Non Reflective"])

        except Exception:
            fail_run("yolo-video-detection", run_id)
            PREDICTION_FAILURES.labels(source="video").inc()
            APPLICATION_ERRORS.labels(component="video_detection").inc()
            raise

        finally:
            if cap is not None:
                cap.release()

            if writer is not None:
                writer.release()

            temp_in.unlink(missing_ok=True)

        st.success(
            f"Video analysis complete · {frame_no:,} frames read"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Reflective detections",
            totals["Reflective"]
        )

        c2.metric(
            "Non-reflective detections",
            totals["Non Reflective"]
        )

        c3.metric(
            "Total detections",
            sum(totals.values())
        )

        st.metric(
            "Total inference time",
            f"{inference_total:.2f} seconds"
        )

        if temp_out.exists() and temp_out.stat().st_size:
            st.video(temp_out.read_bytes())

            st.download_button(
                "↓ Download annotated video",
                temp_out.read_bytes(),
                "lumen_annotated_video.mp4",
                "video/mp4"
            )

        if csv_bytes is not None:
            st.download_button(
                "↓ Download video detection CSV",
                csv_bytes,
                "lumen_video_detections.csv",
                "text/csv"
            )



# ---------------------------- Analytics ----------------------------
elif page == "Analytics & Reports":

    st.markdown(
        '<div class="section-title">Session analytics & exports</div>',
        unsafe_allow_html=True
    )

    history = st.session_state.history

    if not history:

        st.markdown(
            '<div class="panel">'
            '<h3 style="color:#e9f1f7">No session data yet</h3>'
            '<p style="color:#8da0b3">'
            'Analyze an image or video to populate this workspace. '
            'Live camera detections are shown in the monitor while streaming.'
            '</p>'
            '</div>',
            unsafe_allow_html=True
        )

    else:
        df = pd.DataFrame(history)

        total = len(df)

        ref_count = int(
            df["Class"].astype(str).str.lower().str.contains("reflect").sum()
            -
            df["Class"].astype(str).str.lower().str.contains("non reflect").sum()
        )

        non_count = int(
            df["Class"].astype(str).str.lower().str.contains("non reflect").sum()
        )

        avg = float(df["Confidence (%)"].mean())

        render_kpis(
            ref_count,
            non_count,
            total,
            avg
        )

        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            counts = (
                df["Class"]
                .value_counts()
                .rename_axis("Class")
                .reset_index(name="Detections")
            )

            fig = px.bar(
                counts,
                x="Class",
                y="Detections",
                color="Class",
                title="Detections by class",
                template="plotly_dark"
            )

            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                showlegend=False,
                margin=dict(l=10, r=10, t=45, b=10)
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with chart_col2:
            fig2 = px.histogram(
                df,
                x="Confidence (%)",
                nbins=12,
                title="Confidence distribution",
                template="plotly_dark"
            )

            fig2.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=10, r=10, t=45, b=10)
            )

            st.plotly_chart(
                fig2,
                use_container_width=True
            )

        st.dataframe(
            df.tail(500),
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "↓ Download complete session CSV",
            df.to_csv(index=False).encode("utf-8-sig"),
            "lumen_session_report.csv",
            "text/csv"
        )

else:
    st.subheader("Project overview")
    st.write(
        "This dashboard uses a custom-trained YOLOv8 Small model to detect road signs "
        "and classify them as Reflective or Non Reflective."
    )
    st.write("Model classes:")
    st.write(CLASS_NAMES)
    st.info(
        "Use predictions as decision support only. Verify results manually before "
        "taking road-safety or maintenance action."
    )
    st.caption("Detection confidence is not the same as overall model accuracy.")

# ---------------------------- Footer ----------------------------
st.markdown(
    "<hr><div style='display:flex;justify-content:space-between;"
    "color:#71879a;font-size:11px'>"
    "<span>LUMEN TRAFFIC INTELLIGENCE - YOLOv8 SMALL</span>"
    "<span>LOCAL INFERENCE - MODEL FILE: best.pt</span>"
    "</div>",
    unsafe_allow_html=True
)