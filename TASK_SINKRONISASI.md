# Tugas: Sinkronkan kode Chatbot & Presensi Wajah dengan dokumen C400 v5 dan C500 v5

Kerjakan per FASE. Berhenti di akhir setiap fase dan tunggu persetujuan saya sebelum lanjut.

---

## FASE 1 – Audit (read-only, JANGAN ubah file apa pun)
1. Jelajahi `fast-rag-chatbot/` dan `fast-face-recognition/`. Boleh pakai subagent Explore untuk menyisir kedua repo
   secara paralel. Kalau repo backend Putra tersedia, baca skema Zod di
   `backend/src/models/firestore.models.ts` dan gateway `backend/src/services/aiMicroservices.gateway.ts`.
2. Bandingkan kode dengan daftar persyaratan di bagian A–C di bawah.
3. Tulis `AUDIT_SINKRONISASI.md` di folder workspace berisi tabel:
   | No | Persyaratan dokumen | Kondisi di kode (file:baris) | Status (Sesuai / Beda / Tidak ada) | Usulan |
4. Isi juga **tabel nilai aktual dari kode**: `MATCH_THRESH`, `MATCH_MARGIN`, `MIN_FACE_PX`, ambang liveness,
   metode liveness pasif dan aktif, batas jam "Terlambat", jumlah sampel pendaftaran per orang, lokasi penyimpanan
   embedding, peran `openai/gpt-oss-20b`, chunk size/overlap, ambang cosine, TTL cache, batas rate limit,
   penyimpanan riwayat chat, penyimpanan feedback.
5. Buat rencana perubahan per file, lalu **berhenti** dan tampilkan ringkasannya.

---

## FASE 2 – Implementasi (setelah saya setujui rencana Fase 1)
Kerjakan berurutan, gunakan todo list, dan jalankan `pytest` setelah setiap butir.

### A. Arsitektur (kedua layanan)

**A1. Firebase per layanan**
- Setiap layanan memakai proyek Firebase sendiri (Cloud Firestore), BUKAN Firestore backend utama.
  Kredensial lewat env var (`FIREBASE_PROJECT_ID`, `FIREBASE_CLIENT_EMAIL`, `FIREBASE_PRIVATE_KEY` atau path JSON).
- Ganti penyimpanan utama lama (SQLite, file JSON/CSV/JSONL, Map di memori) dengan Firestore.
  File lokal boleh tetap ada hanya sebagai cache atau buffer offline, dan harus dijelaskan di README.
- Nama koleksi WAJIB: chatbot → `chat_logs`, `knowledge_base`; presensi → `attendance_logs`.
- Nama field disamakan dengan skema web utama (Zod backend Putra). Kalau tidak bisa diakses, buat daftar field
  usulan dan tanyakan ke saya sebelum menulis ke Firestore.

**A2. Endpoint data untuk backend utama** (sesuai gateway C400 Kode 2.6)
| Layanan | Endpoint | Header auth | Env var |
|---|---|---|---|
| fast-rag-chatbot | `GET /api/docs` | `x-admin-token` | `FAST_RAG_ADMIN_TOKEN` |
| fast-face-recognition | `GET /api/data` | `X-Pin` | `FAST_FACE_ADMIN_PIN` |
- Balas JSON; header salah atau kosong → 401.
- Chatbot: sediakan data `chat_logs` dan statistik dasbor. Presensi: data `attendance_logs`
  (filter tanggal dan kelas TK-A/TK-B).
- Dokumentasikan bentuk respons di README.

**A3. Single Sign-On (SSO) lewat API backend utama**
1. Dasbor AI dibuka tanpa sesi valid → redirect ke `MAIN_WEB_LOGIN_URL` dengan parameter URL kembali.
2. User login/signup di web utama → kembali ke dasbor AI membawa token.
3. Sebelum menampilkan fitur, validasi token ke `AUTH_VERIFY_URL` (API backend utama), termasuk `is_verified` dan `role`.
4. Token invalid, kedaluwarsa, atau dicabut → 401 dan redirect lagi ke web utama.
- Buat sebagai dependency/middleware FastAPI yang dipakai ulang di semua route UI dan API pengguna.
- Hapus login lokal untuk pengguna (akun admin SQLite, hash PBKDF2 lokal, PIN sebagai login UI).
  Token/PIN di A2 tetap khusus untuk server-ke-server.
- Role: fitur admin (kelola wajah, upload dokumen, dasbor statistik) hanya untuk `admin`. Guru dan wali murid
  dibatasi ke kelasnya (CBAC).
- Cache hasil validasi token maksimal 60 detik.
- Nama parameter redirect dan format respons `AUTH_VERIFY_URL`: tanyakan ke saya, jangan ditebak.

### B. Chatbot Kak Bina – nilai acuan dokumen (cek, jangan diubah kalau beda; laporkan)
- LLM `openai/gpt-oss-120b` (Groq); fallback `openai/gpt-oss-20b`, `qwen/qwen3.8-27b` + quota tracker.
- Prompt guard `meta-llama/llama-prompt-guard-2-86m` + `gpt-oss-safeguard-20b`, mode logging-only.
- Embedding `paraphrase-multilingual-MiniLM-L12-v2`; hybrid cosine + BM25 via RRF; rerank 15 kandidat dengan
  `mmarco-mMiniLMv2-L12-H384-v1`.
- Chunk 800 karakter / overlap 150, structured chunking + contextual chunk header.
- Konteks maks 4.500 karakter (umum) / 7.000 (topik kritis); ambang cosine minimum 0,25.
- Query rewriting + perluasan waktu relatif ke hari WIB.
- Topik kritis (biaya, jadwal, tanggal, pendaftaran): wajib sitasi [n] dan angka cocok dokumen, kalau gagal →
  pesan aman + tombol WhatsApp admin.
- OCR Tesseract `ind+eng`; TTL cache 1.800 detik; SSE di `POST /api/chat/stream`.
- Rate limit 15 pesan/menit per pengunjung → HTTP 429 + `Retry-After`.
- Upload dari web: PDF/DOCX/TXT/MD maks 10 MB, re-index di background.

Perbaikan chatbot:
1. Riwayat chat → koleksi `chat_logs` (bukan perangkat/localStorage); hapus otomatis setelah 5 hari
   (TTL policy Firestore atau job terjadwal); bisa dihapus manual.
2. Feedback dari `feedback.jsonl` → Firestore (ikuti skema web utama). Dasbor statistik membaca dari situ.
3. Metadata dokumen → koleksi `knowledge_base`. File asli dan indeks vektor boleh tetap lokal (`docs/`, `.rag_index/`).
4. JANGAN ubah pemanggilan `gpt-oss-20b`; cukup cari dan laporkan perannya (log Groq menunjukkan model ini
   dipanggil di setiap request).

### C. Presensi Wajah – nilai acuan dokumen
- YuNet + SFace (embedding 128-d ternormalisasi), CPU-only; deteksi penuh tiap 3 frame + optical flow.
- Skor per orang = rata-rata 2 sampel terbaik; ambang 0,40, margin 0,05, konfirmasi 3 kali beruntun;
  liveness pasif 0,60.
- Embedding terenkripsi AES-256-GCM; consent subjek data; audit log berantai hash; foto tidak disimpan.
- Kehadiran → Firestore `attendance_logs` + rekap Google Sheets; tetap jalan offline dan sinkron ulang.

Perbaikan presensi:
1. **Bug `match()`**: saat ini mengembalikan nama walau `score < MATCH_THRESH`:
   ```python
   if name is not None and score >= MATCH_THRESH and margin < MATCH_MARGIN:
       return None, "", score
   return name, pid, score
   ```
   Perbaiki: kembalikan identitas hanya jika `score >= MATCH_THRESH` DAN `margin >= MATCH_MARGIN`, selain itu unknown.
   Tambahkan unit test (skor di bawah ambang, margin kurang, kasus valid).
2. Laporkan metode liveness: pasif (model apa?) dan aktif (tantangan gerakan apa?), cara keduanya digabung, dan
   perilaku pada mode CCTV headless.
3. Aturan status "Terlambat" lewat config/env (`LATE_AFTER`). Tanyakan jam masuk TK ke saya, jangan ditebak.
4. Embedding: usulkan tetap file lokal terenkripsi atau pindah ke Firestore (terenkripsi), beserta alasannya.
   Tunggu keputusan saya sebelum memindahkan.
5. Sinkron Google Sheets tanpa duplikasi catatan harian; ekspor CSV tetap jalan.
6. Endpoint koreksi manual status kehadiran untuk guru/admin (dipakai web utama), tercatat di audit log.

---

## FASE 3 – Verifikasi
Jalankan `pytest` di kedua repo dan pastikan test berikut ada dan lulus (kode skenario sesuai C500):
- SSO A111–A113: tanpa token → redirect; token valid → masuk; token kedaluwarsa/palsu → 401 + redirect
  (mock `AUTH_VERIFY_URL`).
- Chatbot: B103 (di luar knowledge base ditolak), B107 (riwayat di Firestore + TTL 5 hari),
  B108 (prompt injection tidak dituruti dan tercatat), B112 (429 + Retry-After), B113 (feedback ke Firestore).
- Presensi: C105 (kehadiran ke Firestore + Sheets tanpa duplikasi), C106 (wajah tak terdaftar ditolak),
  C108 (spoof ditolak), C109 (wajah baru langsung dikenali), unit test `match()`.
- Endpoint A2 menolak request tanpa header yang benar.
Gunakan emulator Firestore atau mock untuk test; jangan menulis ke Firebase production.

---

## FASE 4 – Laporan
Buat `LAPORAN_SINKRONISASI.md` di root setiap repo (Bahasa Indonesia):
1. Daftar perubahan: file → apa yang diubah → alasan.
2. Tabel nilai aktual dari kode (daftar sama dengan Fase 1 butir 4), untuk saya salin ke C400/C500.
3. Ketidaksesuaian dokumen ↔ kode yang tidak diubah, beserta usulan mana yang diubah (kode atau dokumen).
4. Nama endpoint final (data, SSO, koreksi presensi) + contoh respons JSON, untuk diserahkan ke Putra.
5. Hal yang masih butuh keputusan saya atau Putra.
Tampilkan ringkasan `git diff --stat` per repo. JANGAN commit.
