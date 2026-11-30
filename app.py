import os
import tempfile
from io import BytesIO
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="LUMEN | Road Sign Intelligence", page_icon="🚦", layout="wide")
st.title("🚦 LUMEN — Road Sign Intelligence")
st.caption("AI-assisted reflectivity detection for proactive road safety maintenance")

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/best.pt"))
CLASS_NAMES = {0: "Non Reflective", 1: "Reflective"}

@st.cache_resource
def load_model(path):
    return YOLO(path)

def detect(model, image, confidence):
    result = model.predict(source=image, conf=confidence, verbose=False)[0]
    annotated = cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB)
    rows = []
    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls.item())
            score = float(box.conf.item())
            coords = [round(float(v), 2) for v in box.xyxy[0].tolist()]
            rows.append({
                "Class": CLASS_NAMES.get(class_id, str(result.names.get(class_id, class_id))),
                "Confidence": round(score, 4),
                "X1": coords[0], "Y1": coords[1], "X2": coords[2], "Y2": coords[3]
            })
    return annotated, pd.DataFrame(rows)

if not MODEL_PATH.is_file():
    st.error(f"Model weights not found: {MODEL_PATH}")
    st.write("Place your trained best.pt file at models/best.pt, or set the MODEL_PATH environment variable.")
    st.stop()

try:
    model = load_model(str(MODEL_PATH.resolve()))
except Exception as error:
    st.error("Unable to load the YOLO model. Check your Python, PyTorch, and Ultralytics installation.")
    st.exception(error)
    st.stop()

with st.sidebar:
    st.header("Detection settings")
    confidence = st.slider("Confidence threshold", 0.10, 0.95, 0.25, 0.05)
    st.caption("A higher threshold may reduce the number of detections.")

image_tab, video_tab, about_tab = st.tabs(["Image analysis", "Video analysis", "About"])

with image_tab:
    upload = st.file_uploader("Upload a road-sign image", type=["jpg", "jpeg", "png", "bmp"])
    if upload:
        original = Image.open(upload).convert("RGB")
        with st.spinner("Analyzing image..."):
            annotated, detections = detect(model, original, confidence)
        left, right = st.columns(2)
        left.image(original, caption="Original image", use_container_width=True)
        right.image(annotated, caption="Annotated detections", use_container_width=True)
        reflective = int((detections["Class"] == "Reflective").sum()) if not detections.empty else 0
        non_reflective = int((detections["Class"] == "Non Reflective").sum()) if not detections.empty else 0
        c1, c2, c3 = st.columns(3)
        c1.metric("Total detections", len(detections))
        c2.metric("Reflective", reflective)
        c3.metric("Non-reflective", non_reflective)
        if detections.empty:
            st.info("No signs detected at this confidence threshold.")
        else:
            st.subheader("Detection details")
            st.dataframe(detections, use_container_width=True, hide_index=True)
            st.download_button("Download CSV", detections.to_csv(index=False).encode("utf-8"),
                               "image_detection_report.csv", "text/csv")
        buffer = BytesIO()
        Image.fromarray(annotated).save(buffer, format="PNG")
        st.download_button("Download annotated image", buffer.getvalue(),
                           "annotated_road_signs.png", "image/png")

with video_tab:
    video = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])
    if video:
        st.video(video)
        interval = st.number_input("Analyze every Nth frame", min_value=1, max_value=120, value=15)
        limit = st.number_input("Maximum sampled frames", min_value=1, max_value=500, value=100)
        if st.button("Analyze video", type="primary"):
            suffix = Path(video.name).suffix or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
                temp.write(video.getbuffer())
                temp_path = temp.name
            records = []
            cap = cv2.VideoCapture(temp_path)
            total = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
            progress = st.progress(0)
            sampled = 0
            try:
                frame_index = 0
                while cap.isOpened() and sampled < int(limit):
                    ok, frame = cap.read()
                    if not ok:
                        break
                    frame_index += 1
                    if frame_index % int(interval) == 0:
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        _, frame_detections = detect(model, rgb, confidence)
                        for _, row in frame_detections.iterrows():
                            item = row.to_dict()
                            item["Frame"] = frame_index
                            records.append(item)
                        sampled += 1
                    progress.progress(min(frame_index / total, 1.0))
                cap.release()
            finally:
                try:
                    os.remove(temp_path)
                except OSError:
                    pass
            st.session_state["video_report"] = pd.DataFrame(records)
            st.session_state["video_sampled"] = sampled
            st.success(f"Analyzed {sampled} sampled frames.")
    if "video_report" in st.session_state:
        report = st.session_state["video_report"]
        st.metric("Sampled frames analyzed", st.session_state.get("video_sampled", 0))
        if report.empty:
            st.info("No signs detected in the sampled frames.")
        else:
            counts = report["Class"].value_counts()
            a, b, c = st.columns(3)
            a.metric("Total detections", len(report))
            b.metric("Reflective", int(counts.get("Reflective", 0)))
            c.metric("Non-reflective", int(counts.get("Non Reflective", 0)))
            st.dataframe(report, use_container_width=True, hide_index=True)
            st.download_button("Download video CSV", report.to_csv(index=False).encode("utf-8"),
                               "video_detection_report.csv", "text/csv")

with about_tab:
    st.subheader("Project overview")
    st.write("This dashboard uses a custom-trained YOLOv8 Small model to classify detected road signs as Reflective or Non Reflective.")
    st.info("Use predictions as decision support only. Verify results manually before taking road-safety or maintenance action.")
    st.caption("Detection confidence is not the same as overall model accuracy.")
