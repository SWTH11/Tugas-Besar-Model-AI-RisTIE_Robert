import streamlit as st
from ultralytics import YOLO
import easyocr
import cv2
import numpy as np
from PIL import Image
import tempfile
import os

st.set_page_config(
    page_title="Deteksi Pelanggar Lalu Lintas",
    page_icon="🚦",
    layout="wide"
)

@st.cache_resource
def load_models():
    yolo_model = YOLO("best.pt")  # Bobot model hasil training Roboflow
    ocr_reader = easyocr.Reader(['en'], gpu=False)  # Mode CPU agar aman di cloud gratis
    return yolo_model, ocr_reader

def analyze_frame(img_array, model, reader, conf_threshold=0.15):
    """Menganalisis 1 frame gambar (RGB)."""
    results = model.predict(img_array, conf=conf_threshold, imgsz=320, verbose=False)[0]

    # Langsung gunakan output plot() agar warna RGB tetap normal (tidak biru)
    annotated_img = results.plot()

    detected_classes = [model.names[int(box.cls[0])] for box in results.boxes]
    conf_scores = [round(float(box.conf[0]), 2) for box in results.boxes]

    # Cek keberadaan helm & tanpa helm berdasarkan nama class
    helmet_detected = any(
        "helmet" in c.lower() and "no" not in c.lower() and "without" not in c.lower()
        for c in detected_classes
    )
    no_helmet_detected = any(
        "no_helmet" in c.lower() or "no-helmet" in c.lower() or "without" in c.lower()
        for c in detected_classes
    )
    plate_boxes = [box for box in results.boxes if "plate" in model.names[int(box.cls[0])].lower()]

    plate_texts = []
    # 1. Coba OCR dari potongan kotak plat nomor hasil YOLO
    for box in plate_boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        crop_plate = img_array[y1:y2, x1:x2]
        if crop_plate.size > 0:
            ocr_res = reader.readtext(crop_plate, detail=0)
            if ocr_res:
                plate_texts.append(" ".join(ocr_res).upper())

    # 2. Fallback: jika kotak plate tidak terdeteksi YOLO, baca teks di separuh bawah gambar
    if not plate_texts:
        h = img_array.shape[0]
        bottom_half = img_array[int(h * 0.45):, :]
        ocr_fallback = reader.readtext(bottom_half, detail=0)
        candidates = [
            t.upper() for t in ocr_fallback
            if len(t.strip()) >= 3 and any(ch.isdigit() for ch in t)
        ]
        if candidates:
            plate_texts.append(" ".join(candidates))

    # Logika Penentuan Pelanggaran (ketat: wajib ada helm & plat)
    violations = []
    if no_helmet_detected:
        violations.append("Tidak memakai helm")
    elif not helmet_detected:
        violations.append("Helm tidak terdeteksi pada pengendara")

    if len(plate_boxes) == 0 and not plate_texts:
        violations.append("Tidak ada / tidak terdeteksi plat nomor")

    return annotated_img, violations, plate_texts, list(zip(detected_classes, conf_scores))

st.title("🚦 Sistem Deteksi Pelanggaran Lalu Lintas")
st.write("Upload **foto** atau **video** pengendara untuk mengecek penggunaan **helm** dan **keberadaan plat nomor** secara real-time.")

conf_slider = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.05,
    max_value=0.90,
    value=0.15,
    step=0.05
)

tab_img, tab_vid = st.tabs(["📷 Upload Gambar", "🎥 Upload Video"])

# ==================== TAB GAMBAR ====================
with tab_img:
    use_dummy = st.checkbox("🧪 Gunakan Data Dummy (Untuk Pengujian Cepat)")
    img_array = None
    image = None

    if use_dummy:
        # Cek jika ada file foto dummy asli di folder proyek / GitHub
        if os.path.exists("dummy_test.jpg"):
            image = Image.open("dummy_test.jpg").convert("RGB")
            img_array = np.array(image)
        else:
            # Otomatis buat gambar dummy ilustrasi jika dummy_test.jpg belum di-upload
            dummy_canvas = np.full((360, 480, 3), 230, dtype=np.uint8)
            cv2.rectangle(dummy_canvas, (150, 220), (330, 300), (20, 20, 20), -1)  # Area plat nomor
            cv2.rectangle(dummy_canvas, (150, 220), (330, 300), (255, 255, 255), 3)
            cv2.putText(dummy_canvas, "B 6964 UJO", (162, 272), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
            cv2.circle(dummy_canvas, (240, 120), 45, (180, 120, 90), -1)  # Ilustrasi kepala tanpa helm
            cv2.putText(dummy_canvas, "DATA DUMMY PENGUJIAN", (110, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 200), 2)
            img_array = dummy_canvas
            image = Image.fromarray(img_array)
        st.info("Mode Data Dummy aktif. Langsung klik tombol **Analisis Gambar** di bawah untuk mengetes!")
    else:
        uploaded_file = st.file_uploader("Upload Gambar (JPG/PNG)", type=["jpg", "jpeg", "png"])
        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert("RGB")
            img_array = np.array(image)

    if image is not None and img_array is not None:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Gambar Asli")
            st.image(image, use_container_width=True)

        if st.button("Analisis Gambar", type="primary"):
            with st.spinner("Menganalisis gambar..."):
                model, reader = load_models()
                annotated_img, violations, plate_texts, detections = analyze_frame(
                    img_array, model, reader, conf_threshold=conf_slider
                )

                with col2:
                    st.subheader("Hasil Deteksi AI")
                    st.image(annotated_img, use_container_width=True)

                st.divider()
                st.subheader("📋 Laporan Analisis")

                with st.expander("🔍 Detail Debug Model"):
                    st.write("**Daftar Class di `best.pt`:**", model.names)
                    st.write(
                        "**Objek Terdeteksi:**",
                        detections if detections else "Tidak ada (coba turunkan Confidence Threshold di sidebar kiri)"
                    )

                if violations:
                    st.error(f"🚨 **STATUS: PELANGGAR** — Alasan: {', '.join(violations)}")
                else:
                    st.success("✅ **STATUS: PATUH** — Menggunakan helm dan plat nomor terdeteksi.")

                if plate_texts:
                    st.info(f"🔢 **Nomor Plat Terbaca:** {', '.join(plate_texts)}")
                else:
                    st.warning("🔢 **Nomor Plat:** Tidak terdeteksi / dicatat sebagai pelanggar tanpa plat.")

# ==================== TAB VIDEO ====================
with tab_vid:
    uploaded_video = st.file_uploader("Upload Video Pengujian (MP4/AVI/MOV)", type=["mp4", "avi", "mov"])
    frame_skip = st.slider(
        "Proses setiap N frame (lebih besar = lebih cepat)",
        min_value=5,
        max_value=30,
        value=15
    )

    if uploaded_video is not None:
        st.video(uploaded_video)

        if st.button("Analisis Video", type="primary"):
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tfile.write(uploaded_video.read())
            video_path = tfile.name

            model, reader = load_models()
            cap = cv2.VideoCapture(video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            progress_bar = st.progress(0)
            frame_placeholder = st.empty()
            status_placeholder = st.empty()

            all_violations = set()
            all_plates = set()
            violation_frames = 0
            processed_frames = 0
            frame_idx = 0

            with st.spinner("Sedang menganalisis video frame demi frame..."):
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break

                    if frame_idx % frame_skip == 0:
                        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        annotated_img, violations, plate_texts, _ = analyze_frame(
                            rgb_frame, model, reader, conf_threshold=conf_slider
                        )

                        frame_placeholder.image(
                            annotated_img,
                            caption=f"Frame #{frame_idx}",
                            use_container_width=True
                        )

                        processed_frames += 1
                        if violations:
                            violation_frames += 1
                            all_violations.update(violations)
                        if plate_texts:
                            all_plates.update(plate_texts)

                        status_placeholder.info(
                            f"Memproses frame {frame_idx}/{total_frames} | "
                            f"Frame terindikasi pelanggaran: {violation_frames}/{processed_frames}"
                        )

                    frame_idx += 1
                    if total_frames > 0:
                        progress_bar.progress(min(frame_idx / total_frames, 1.0))

            cap.release()
            os.remove(video_path)

            st.divider()
            st.subheader("📋 Ringkasan Analisis Video")
            if all_violations:
                st.error(
                    f"🚨 **STATUS: PELANGGARAN TERDETEKSI** — "
                    f"({violation_frames} dari {processed_frames} frame yang diuji) | "
                    f"Jenis: {', '.join(sorted(all_violations))}"
                )
            else:
                st.success(f"✅ **STATUS: PATUH** — Tidak ada pelanggaran pada {processed_frames} frame yang diuji.")

            if all_plates:
                st.info(f"🔢 **Nomor Plat Terbaca:** {', '.join(sorted(all_plates))}")
            else:
                st.warning("🔢 **Nomor Plat:** Tidak terdeteksi pada video ini.")
