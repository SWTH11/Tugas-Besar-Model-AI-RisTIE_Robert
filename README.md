1. Persiapan Folder & Software
Pastikan Python 3.11 sudah terpasang di laptop.

Buka folder proyek ristie-traffic-ai di VS Code.

Pastikan file ini ada sejajar di dalam satu folder:

app.py (kode website Streamlit)

best.pt (bobot model YOLOv8 hasil training)

requirements.txt (daftar library)

README.md (dokumentasi)

2. Buat & Siapkan Virtual Environment (Cukup 1x di Awal)
Buka Terminal di VS Code (Ctrl + ~), lalu jalankan perintah ini satu per satu:

DOS
py -3.11 -m venv venv
Tunggu beberapa detik sampai folder venv terbentuk.

3. Install Semua Library (Cukup 1x di Awal)
Salin dan jalankan perintah ini di Terminal VS Code:

DOS
venv\Scripts\python.exe -m pip install -r requirements.txt
(Atau kalau belum ada requirements.txt, pakai: venv\Scripts\python.exe -m pip install streamlit ultralytics easyocr opencv-python-headless pillow numpy torch torchvision.)

4. Jalankan Website AI (Setiap Mau Membuka Aplikasi)
Setiap kali kamu ingin menjalankan atau mendemokan webnya, cukup ketik 1 perintah ini di Terminal VS Code:

DOS
venv\Scripts\python.exe -m streamlit run app.py
Browser akan otomatis terbuka di alamat http://localhost:8501.

Kalau browser tidak terbuka otomatis, cukup klik/buka alamat http://localhost:8501 di Chrome/Edge.

Cara menghentikan server: Kembali ke Terminal VS Code, lalu tekan Ctrl + C.

5. Cara Menggunakan Aplikasi di Browser
Di sidebar kiri, atur Confidence Threshold (default 0.15 untuk model training cepat).

Pilih tab 📷 Upload Gambar (JPG/PNG) atau 🎥 Upload Video (MP4/AVI/MOV).

Klik tombol Analisis Gambar atau Analisis Video.

Aplikasi akan menampilkan kotak deteksi AI, pembacaan plat nomor (OCR), serta status PATUH atau PELANGGAR.