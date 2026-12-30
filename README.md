# 🚦 Sistem Deteksi Pelanggaran Lalu Lintas (End-to-End AI Web Deployment)

Proyek **Tugas Besar Training Ristie** — aplikasi web publik berbasis AI yang mendeteksi **penggunaan helm** dan **keberadaan plat nomor** pengendara sepeda motor secara *real-time* dari input **gambar maupun video**.

- **Link Website Publik:** (https://tugas-besar-model-ai-ristierobert-xd34nk6hdyskjfntabwzh4.streamlit.app/)
- **Link Repository GitHub:** https://github.com/SWTH11/Tugas-Besar-Model-AI-RisTIE_Robert

---
## 1. Arsitektur Sistem & Alur Jaringan

Aplikasi ini menggabungkan model **Computer Vision (YOLOv8 + EasyOCR)** dengan antarmuka web **Streamlit** yang di-deploy secara publik melalui **Streamlit Community Cloud**.
```text
[User Browser (Client)]
        │
        │  1. HTTP GET (membuka halaman web HTTPS)
        ▼
[Reverse Proxy Streamlit Cloud (TLS / HTTPS)]
        │
        │  2. Port Binding ke Server Streamlit (Port 8501)
        ▼
[Server Python — app.py (Streamlit)]
        │
        │  3. HTTP POST / WebSocket (User meng-upload Gambar/Video)
        ▼
[Pipeline AI Inferensi]
   ├── Tahap 1: Preprocessing (PIL/OpenCV -> NumPy RGB Array)
   ├── Tahap 2: Deteksi Objek (YOLOv8 Custom Model: best.pt)
   ├── Tahap 3: OCR Plat Nomor (EasyOCR pada crop kotak plat / fallback)
   └── Tahap 4: Logika Keputusan (PATUH / PELANGGAR)
        │
        │  4. HTTP Response / WebSocket Update
        ▼
[User Browser menampilkan Gambar/Video Beranotasi & Laporan Status]

Cara Menjalankan Secara Lokal:
# 1. Buat virtual environment (Python 3.11)
py -3.11 -m venv venv

# 2. Install seluruh library
venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. Jalankan web Streamlit
venv\Scripts\python.exe -m streamlit run app.py
