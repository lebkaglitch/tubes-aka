# Analisis Perbandingan Quick Sort Rekursif vs. Iteratif pada Graf Sosial Facebook

Tugas Besar Analisis Kompleksitas Algoritma (AKA) — Semester Ganjil 2026/2027  
Program Studi S-1 Informatika, Fakultas Informatika, Telkom University (Kelas IF-49-03)

## Anggota Kelompok
- **Agung Kaleb Sasauw** — 103012500211
- **Muhammad Rifkhy Fazriyan** — 103012500064
- **Muhammad Kaysan Parsa Rifandiputra** — 103012500181

## Struktur Repositori
- `app.py` — Aplikasi web interaktif berbasis Streamlit untuk pengujian lintas ukuran input `n`, perbandingan *running time*, jumlah perbandingan, *swap*, serta kedalaman *stack* (Rekursif vs. Iteratif).
- `main.ipynb` — Notebook eksperimen lengkap (4 skenario distribusi data, uji skala penuh 4.039 akun & 88.234 relasi, serta eksplorasi *ego network*).
- `facebook_combined.txt` — Dataset utama graf pertemanan Facebook (Stanford SNAP: 4.039 node, 88.234 edge).
- `facebook/` — Berkas *ego network* individual untuk eksplorasi tambahan.
- `requirements.txt` — Daftar dependensi Python untuk menjalankan aplikasi web.

## Cara Menjalankan Aplikasi Web (Streamlit)

1. Clone repositori ini:
   ```bash
   git clone [https://github.com/lebkaglitch/tubes-aka.git](https://github.com/lebkaglitch/tubes-aka.git)
   cd tubes-aka
   ```
2. Install dependensi:
   ```bash
   pip install -r requirements.txt
   ```
3. Jalankan aplikasi:
   ```bash
   streamlit run app.py
   ```
4. Buka alamat lokal yang muncul di terminal (umumnya `http://localhost:8501`).
