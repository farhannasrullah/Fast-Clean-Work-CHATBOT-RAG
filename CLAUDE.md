# CLAUDE.md – Workspace Capstone TK Bina Fitrah (Farhan: Chatbot + Presensi Wajah)

## Konteks
- Proyek: Sistem Informasi Akademik Terintegrasi CCTV dan AI – TK Bina Fitrah (capstone Teknik Komputer Undip).
- Saya (Farhan) memegang dua layanan:
  - `fast-rag-chatbot/` – AI Chatbot "Kak Bina" (Python, FastAPI, RAG hibrida, Groq API)
  - `fast-face-recognition/` – Presensi Wajah (Python, OpenCV YuNet + SFace, CPU-only)
- Backend utama dan web utama dipegang Putra (Node.js/Express + React). Repo backend Putra hanya boleh DIBACA.
- Acuan kebenaran: dokumen C400 v5 (implementasi) dan C500 v5 (pengujian). Rangkumannya ada di `TASK_SINKRONISASI.md`.

## Aturan kerja
- Komunikasi dan laporan dalam Bahasa Indonesia; istilah teknis boleh bahasa Inggris.
- Baca kode dulu sebelum mengubah. Jangan menebak isi file.
- Kerjakan di branch baru `sync-dokumen-c400-c500` pada setiap repo. Jangan commit atau push tanpa saya minta.
- Perubahan kecil dan terfokus. Jangan refactor, rename massal, atau upgrade dependency yang tidak diminta.
- Minta izin sebelum: install dependency baru, menghapus file, mengubah skema data yang sudah berisi data,
  atau menjalankan perintah yang menyentuh Firebase/Google Sheets production.
- Semua URL, secret, dan kredensial lewat environment variable. Perbarui `.env.example`.
  Jangan pernah membaca isi atau commit `.env`, service account JSON, atau `faces_db.enc`.
- Setelah setiap perubahan, jalankan `pytest` di repo terkait. Test yang gagal harus diperbaiki atau dilaporkan.
- Kalau nilai di dokumen berbeda dengan kode, JANGAN ubah kode hanya demi menyamakan angka.
  Catat di laporan, lalu tanyakan.
- Kalau butuh endpoint atau field milik backend Putra yang tidak ada di repo, pakai env var dan tanyakan ke saya.
