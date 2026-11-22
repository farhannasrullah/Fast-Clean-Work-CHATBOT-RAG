# Audit Sinkronisasi Kode ↔ Dokumen C400 v5 / C500 v5 (Fase 1)

Tanggal: 22 November 2026. Audit read-only; tidak ada kode yang diubah di fase ini.

| Peran | Lokasi | Branch |
|---|---|---|
| `fast-rag-chatbot` | `C:\Users\LENOVO\Fast-Clean-Work-CHATBOT-RAG` | `sync-dokumen-c400-c500` (sudah berisi perbaikan audit kualitas, belum di-commit) |
| `fast-face-recognition` | `C:\Users\LENOVO\Downloads\Fast Face Recognition` | `main` (branch baru dibuat di Fase 2) |
| Backend Putra (read-only) | `C:\Users\LENOVO\Website-TK-Bina-Fitrah-\backend` | – |

Catatan: `aiMicroservices.gateway.ts` tidak ada di repo backend. Sebagai gantinya dibaca
`services/ragChatbot.service.ts` dan `services/faceRecognition.service.ts` (disetujui).

---

## 1. Temuan lintas repo yang mengubah rencana (perlu keputusan dulu)

1. **Backend utama SUDAH menulis `chat_logs` dan `attendance_logs` ke Firestore-nya sendiri.**
   - `backend/src/controllers/ai.controller.ts:248`: setiap chat dari web utama dicatat di `chat_logs`
     (`profile_id`, `room_id`, `category`, `user_query`, `ai_response`).
   - `backend/src/services/faceRecognition.service.ts:925-990`: CSV absensi dari layanan wajah
     dipetakan ke `attendance_logs` (`child_id`, `room_id`, `status` HADIR/TERLAMBAT).
   - Backend juga sudah punya koreksi manual: `PATCH /attendance/:id/verify` (`api.routes.ts:249`).
   - Kalau A1 dijalankan apa adanya (setiap layanan punya proyek Firebase dengan koleksi bernama sama),
     data yang sama tersimpan di dua proyek dan bisa berbeda isinya. Perlu diputuskan mana sumber kebenarannya.
2. **Semua chat dari web utama datang dari satu IP (server backend).** Backend memanggil `POST /api/chat`
   (`ragChatbot.service.ts:499`) tanpa meneruskan IP pengunjung. Rate limit chatbot (15/menit per IP)
   jadi berlaku untuk **seluruh sekolah sekaligus**, jadi B112 (15/menit per pengunjung) tidak terpenuhi lewat web utama.
3. **Backend memanggil endpoint chatbot yang tidak ada:**
   - `DELETE /api/docs/{nama}` (`ragChatbot.service.ts:720`) → saat ini 405, jadi dokumen tidak pernah terhapus dari RAG.
   - `POST /api/upload?sync=1` (`:421`) mengharapkan index selesai sebelum respons; chatbot mengabaikan `sync`
     dan langsung membalas 202 (index jalan di background).
   - Field `no_docs` di respons `/api/chat` (`:511`) tidak pernah dikirim chatbot.
4. **`GET /api/docs` saat ini publik.** A2 mewajibkan `x-admin-token` (401 bila salah). Backend masih
   memanggilnya TANPA token di dua tempat (`ragChatbot.service.ts:455` dan `:588`, cek kesehatan). Kalau langsung
   dikunci, cek kesehatan dan sinkron dokumen di backend akan gagal.
5. **Nilai liveness di produksi berbeda dengan lokal.** `config.json` (berisi `liveness_thresh: 0.60`)
   dikecualikan dari image Docker (`.dockerignore`), jadi di Railway berlaku bawaan kode **0,80**,
   kecuali env `LIVENESS_THRESH` diisi.

---

## 2. Tabel persyaratan

### A. Arsitektur (kedua layanan)

| No | Persyaratan dokumen | Kondisi di kode (file:baris) | Status | Usulan |
|---|---|---|---|---|
| A1.1 | Proyek Firebase sendiri per layanan, kredensial via env | Chatbot: tidak ada Firebase sama sekali (tidak ada `firebase-admin` di `requirements.txt`). Wajah: `firebase-admin`, kredensial `GOOGLE_CREDENTIALS`/`cloud_config.json` (`cloud_sync.py:26-33`), bukan `FIREBASE_PROJECT_ID/CLIENT_EMAIL/PRIVATE_KEY` | Chatbot: Tidak ada · Wajah: Beda | Tambah env `FIREBASE_*` (wajah: tetap terima `GOOGLE_CREDENTIALS` sebagai alternatif). Chatbot perlu dependency baru `firebase-admin` (**butuh izin**) |
| A1.2 | Penyimpanan utama ke Firestore, file lokal hanya cache/buffer | Chatbot: riwayat di localStorage browser (`app.py:1934-1940`), feedback `logs/feedback.jsonl` (`ops.py:FeedbackStore`), cache memori. Wajah: utama `absensi.csv`, Firestore = salinan via outbox (`cloud_sync.py:1-20`) | Beda | Lihat B1–B3 dan C5. Untuk wajah, CSV tetap jadi buffer offline (sudah ada outbox + catch-up) |
| A1.3 | Koleksi: `chat_logs`, `knowledge_base`, `attendance_logs` | Wajah: `absensi` + `rekap_harian` (`cloud_sync.py:152-153`, bisa diganti env). Chatbot: tidak ada | Beda / Tidak ada | Ganti nama koleksi wajah ke `attendance_logs`; chatbot buat dua koleksi baru. **Tunggu keputusan di bagian 1 no 1** |
| A1.4 | Field mengikuti skema Zod backend | Skema ada di `backend/src/models/firestore.models.ts:126-223` (lihat bagian 4). Field wajah sekarang `tanggal/jam/nama/id/skor/tipe/status/waktu/sumber` (`cloud_sync.py:347-352`) | Beda | Pemetaan butuh `child_id` dan `room_id`, yang tidak dikenal layanan wajah (hanya punya nama + NIS) → perlu keputusan |
| A2 | `GET /api/docs` + `x-admin-token` (`FAST_RAG_ADMIN_TOKEN`); 401 bila salah | `app.py:1460-1464` publik, tanpa header. Token admin chatbot = env `ADMIN_TOKEN` (`security.py:31`) | Beda | Lindungi dengan `require_admin` yang sudah ada; isi `ADMIN_TOKEN` = nilai `FAST_RAG_ADMIN_TOKEN` backend. Tambah data `chat_logs` + statistik. Backend perlu ikut mengirim token (bagian 1 no 4) |
| A2 | `GET /api/data` + `X-Pin` (`FAST_FACE_ADMIN_PIN`); 401; filter tanggal + kelas TK-A/TK-B | `dashboard.py:1970-2001`: sudah dilindungi `X-Pin` (env `ADMIN_PIN`, `dashboard.py:2086`), filter `date` ada. Filter kelas **tidak ada**: data wajah tidak menyimpan kelas | Sebagian | Tambah parameter `kelas`; butuh sumber data kelas (lihat keputusan) |
| A3 | SSO lewat `AUTH_VERIFY_URL`, redirect ke `MAIN_WEB_LOGIN_URL`, cache 60 dtk, role admin/guru/wali | Tidak ada di kedua repo. Chatbot: admin via `X-Admin-Token` (`security.py:41-51`), UI chat publik. Wajah: login PIN (`dashboard.py:700-760`, popup `:1293-1330`). Tidak ada akun SQLite/PBKDF2 di repo wajah ini | Tidak ada | Dependency FastAPI (chatbot) dan pengecekan di handler `http.server` (wajah). Backend punya `GET /api/auth/me` (`api.routes.ts:140`); **format respons dan nama parameter redirect perlu kamu tentukan** |

### B. Chatbot – nilai acuan dokumen

| No | Persyaratan dokumen | Kondisi di kode (file:baris) | Status | Usulan |
|---|---|---|---|---|
| B.1 | LLM `gpt-oss-120b`; fallback `gpt-oss-20b`, `qwen3.8-27b` + quota tracker | `app.py:88,147-149`; `llm_router.py:107-180` | Sesuai | – |
| B.2 | Prompt guard `llama-prompt-guard-2-86m` + `gpt-oss-safeguard-20b`, mode logging-only | `app.py:153-158`, bawaan `PROMPT_GUARD=log` | Sesuai | – |
| B.3 | Embedding MiniLM-L12-v2; hybrid cosine+BM25 via RRF; rerank 15 kandidat mmarco | `app.py:96,111,113-114`; `rag_quality.py:106-121` | Sesuai | – |
| B.4 | Chunk 800/150, structured chunking + contextual header | `app.py:105-106,117`; `rag_quality.py:212` | Sesuai | – |
| B.5 | Konteks 4.500 / 7.000 karakter; cosine min 0,25 | `app.py:115,118-119` | Sesuai | – |
| B.6 | Query rewriting + perluasan waktu relatif WIB | `app.py:256-264, 938-954` | Sesuai | – |
| B.7 | Topik kritis wajib [n] + angka cocok; gagal → pesan aman + WhatsApp | `rag_quality.py:357-423`; ada test di `test_core.py` | Sesuai | – |
| B.8 | OCR `ind+eng`; TTL cache 1.800 dtk; SSE `POST /api/chat/stream` | `app.py:132,127,1586` | Sesuai | – |
| B.9 | 15 pesan/menit per pengunjung → 429 + `Retry-After` | `app.py:1393`; `security.py:76-83` | Sesuai, **kecuali** lewat web utama (bagian 1 no 2) | Backend meneruskan IP asli (`X-Forwarded-For`) + chatbot `TRUST_PROXY=1`, atau batas per `profile_id` setelah SSO |
| B.10 | Upload PDF/DOCX/TXT/MD maks 10 MB, re-index background | `security.py:98-99`: juga menerima xlsx/pptx/csv/jpg/png/webp. 10 MB (`app.py:68`), background (`app.py:1520`) | Beda (lebih luas) | Jangan diubah; usul dokumen diperbarui. Skema `knowledge_base.file_format` di backend hanya PDF/DOCX/DOC/TXT/MD → format lain perlu ditambah di skema atau ditolak |
| B1 | Riwayat chat → `chat_logs`, hapus otomatis 5 hari, bisa dihapus manual | localStorage browser (`app.py:1934-1940`); server stateless (`app.py:1174`) | Tidak ada | Tulis per jawaban ke `chat_logs`; field `expire_at` + TTL policy Firestore (diatur di konsol, tanpa job); endpoint hapus. Butuh `profile_id` dari SSO |
| B2 | Feedback → Firestore; dasbor membaca dari situ | `logs/feedback.jsonl` (`app.py:1271`, `ops.py:FeedbackStore`); dasbor `ops.py:compute_stats` | Tidak ada | Ganti `FeedbackStore` dengan versi Firestore (antarmuka sama `add`/`tail`). **Skema feedback tidak ada di Zod backend** → nama field perlu disetujui |
| B3 | Metadata dokumen → `knowledge_base` | Hanya file di `docs/` | Tidak ada | Tulis/hapus metadata saat upload. Catatan: skema Zod mewajibkan `file_url` dan `profile_id` |
| B4 | Laporkan peran `gpt-oss-20b` (jangan ubah) | Lihat bagian 3 | – | Hanya dilaporkan |

### C. Presensi wajah – nilai acuan dokumen

| No | Persyaratan dokumen | Kondisi di kode (file:baris) | Status | Usulan |
|---|---|---|---|---|
| C.1 | YuNet + SFace 128-d ternormalisasi, CPU; deteksi tiap 3 frame + optical flow | `main.py:125` `DETECT_EVERY = 3`; `main.py:698-715` LK optical flow; model di `models/` | Sesuai | – |
| C.2 | Skor = rata-rata 2 sampel terbaik; ambang 0,40; margin 0,05; konfirmasi 3x | `main.py:614-623` (top-2), `config.py:87-88` (0,40 / 0,05), `main.py:134` `CONFIRM_MATCHES = 3` | Sesuai (tapi ada bug `match()`, C1) | – |
| C.3 | Liveness pasif 0,60 | `config.json:10` = 0,60, tetapi bawaan `config.py:91` = **0,80** dan `config.json` tidak ikut image Docker | Beda di produksi | Set env `LIVENESS_THRESH=0.60` di Railway, atau samakan bawaan. **Tanyakan** (jangan ubah demi dokumen) |
| C.4 | AES-256-GCM, consent, audit log berantai hash, foto tidak disimpan | `privacy.py:8-15,160-193`; consent `privacy.py:333+`; audit hash chain `privacy.py` (Pasal 31); tidak ada `imwrite`, hanya encode JPEG untuk stream (`dashboard.py:669`) | Sesuai | – |
| C.5 | Kehadiran → `attendance_logs` + Google Sheets; offline lalu sinkron ulang | Firestore koleksi `absensi`/`rekap_harian`; Sheets anti-duplikat lewat kolom `key` (`cloud_sync.py:382-392`); outbox + catch-up 5 menit (`cloud_sync.py:239-307`) | Beda (nama koleksi/field) | Lihat A1.3–A1.4 |
| C1 | Bug `match()` | `main.py:634-639`: nama dikembalikan walau `score < MATCH_THRESH`. Pemanggil di `main.py:904` (via `apply_match`, sudah cek skor di `:810`) dan `evaluate.py:168-169` (cek skor sendiri). Tidak ada test di repo | Bug terkonfirmasi | Perbaiki di `match()` sesuai dokumen + unit test 3 kasus |
| C2 | Laporkan metode liveness | Lihat bagian 3 | – | Hanya dilaporkan |
| C3 | Status "Terlambat" via config/env `LATE_AFTER` | Sudah via config/env, tetapi bernama `JAM_TERLAMBAT` (`config.py:85`), bawaan 09:00 (`config.py:66`) | Beda (nama env) | Terima `LATE_AFTER` sebagai alias `JAM_TERLAMBAT`. **Jam masuk TK perlu kamu konfirmasi** |
| C4 | Usulan lokasi embedding | Lihat bagian 3 | – | Usulan: tetap lokal terenkripsi |
| C5 | Sheets tanpa duplikasi harian; ekspor CSV tetap jalan | Kunci `{tanggal}_{nama}_{tipe}` (`cloud_sync.py:107-111`); ekspor `/export` (`dashboard.py:2003-2010`) | Sesuai | Pertahankan |
| C6 | Endpoint koreksi manual (guru/admin), tercatat audit log | Tidak ada di layanan wajah. Backend sudah punya `PATCH /attendance/:id/verify` | Tidak ada | Tergantung keputusan bagian 1 no 1: bisa jadi cukup di backend |

---

## 3. Nilai aktual dari kode

| Nilai | Chatbot | Presensi wajah |
|---|---|---|
| `MATCH_THRESH` | – | 0,40 (`config.py:87`, `config.json`) |
| `MATCH_MARGIN` | – | 0,05 (`config.py:88`) |
| `MIN_FACE_PX` | – | Per profil jarak (`main.py:117-120`): dekat 80, **sedang 70 (bawaan)**, jauh 60. Registrasi CLI 90 (`main.py:158`); scan browser 48 (`dashboard.py:181`) |
| Ambang liveness | – | Lolos ≥ 0,60 (`config.json`) / 0,80 (bawaan kode, berlaku di Docker); palsu < 0,50; 3–8 frame; wajah ≥ 80 px |
| Liveness pasif | – | MiniFASNetV2 (crop 2,7) + MiniFASNetV1SE (crop 4,0), ONNX, rata-rata probabilitas "asli" kedua model dalam jendela 3–8 frame (`liveness.py:7-11,39`) |
| Liveness aktif | – | Tantangan acak menoleh kiri-kanan ATAU dongak-tunduk, diukur dari koordinat afin hidung terhadap mata dan mulut; ambang 0,28, timeout 8 dtk, wajah ≥ 100 px (`liveness.py:13-21`) |
| Penggabungan | – | `liveness_mode`: off / pasif / aktif / **ganda** (keduanya harus lolos). Bawaan `pasif` (`config.py:89`) |
| Mode CCTV headless | – | Mode pasif berjalan tanpa layar; mode aktif butuh layar untuk instruksi (ditampilkan di browser bila ada penonton). CCTV RTSP always-on tetap mencatat walau tidak ada browser (`dashboard.py:22-24`) |
| Batas "Terlambat" | – | Scan masuk setelah 09:00:00 (`JAM_TERLAMBAT`); pulang mulai 11:00 (`JAM_PULANG`); minimal 60 menit masuk→pulang (`config.json`; bawaan kode 120) |
| Sampel pendaftaran | – | CLI 8 (5–10, `main.py:156,1391`); dasbor minimal 3 foto valid (`dashboard.py:170`) |
| Lokasi embedding | – | `faces_db.enc` lokal, AES-256-GCM (`config.py:58`); cadangan terenkripsi ke Firestore `backup_data` hanya jika `FACEDB_PASSPHRASE` diisi (`cloud_backup.py:5-13`) |
| Peran `openai/gpt-oss-20b` | (1) Model **rewrite** pertanyaan lanjutan (`app.py:89`), hanya jika ada riwayat dan pertanyaan pendek/merujuk (`app.py:939`, `needs_rewrite`); (2) **cadangan jawaban pertama** (`app.py:149`); (3) cadangan pencarian web (`app.py:872`). Penjelasan "dipanggil tiap request": batas free tier 120b 8.000 token/menit (`llm_router.py:53`), sedangkan satu jawaban ±4.000–6.000 token, jadi sebagian besar jawaban pindah ke 20b; backend juga selalu mengirim riwayat, jadi rewrite sering jalan | – |
| Chunk size / overlap | 800 / 150 karakter (`app.py:105-106`) | – |
| Ambang cosine | 0,25 (`app.py:115`) | – |
| TTL cache | 1.800 dtk, maks 300 entri (`app.py:127-128`) | – |
| Batas rate limit | Chat 15/menit per IP + 120/menit global; admin 10/menit per IP; feedback 10/menit per IP + 60/menit global; web search 10/menit (`app.py:145,1393-1397`) | PIN salah 5x / 60 dtk → blokir 120 dtk (`dashboard.py:707`) |
| Penyimpanan riwayat chat | localStorage browser (`kb-*`), tidak di server | – |
| Penyimpanan feedback | `logs/feedback.jsonl` lokal, tidak dirotasi | – |

---

## 4. Skema Zod backend (acuan field)

| Koleksi | Field (`firestore.models.ts`) |
|---|---|
| `chat_logs` (:126) | `chat_id`, `profile_id`, `room_id` (nullable), `category` (bawaan `UMUM`), `user_query`, `ai_response`, `timestamp` |
| `knowledge_base` (:150) | `doc_id`, `profile_id`, `file_name`, `file_url`, `storage_path?`, `file_size_bytes?`, `file_format` (PDF/DOCX/DOC/TXT/MD), `category`, `embedding_status` (Tersinkronisasi / Menunggu Konfirmasi), `content_text?`, `content_base64?`, `uploaded_at` |
| `attendance_logs` (:210) | `attendance_id`, `child_id`, `room_id`, `date`, `check_in_time`, `check_out_time`, `snapshot_url`, `confidence`, `status` (HADIR/TERLAMBAT/MENUNGGU/IZIN), `is_manual_verified`, `timestamp` |
| feedback | **Tidak ada skema** di backend |

Usulan field tambahan (tanyakan Putra): `chat_logs.expire_at` (untuk TTL 5 hari), `chat_logs.rid`, dan skema baru
`chat_feedback` {`rid`, `profile_id`, `rating`, `comment`, `timestamp`}.

---

## 5. Rencana perubahan per file (Fase 2, setelah disetujui)

### Chatbot (`Fast-Clean-Work-CHATBOT-RAG`)
| File | Perubahan |
|---|---|
| `requirements.txt` | + `firebase-admin` (**izin install**) |
| `firestore_store.py` (baru, kecil) | Klien Firestore dari env `FIREBASE_*`; tulis `chat_logs` (+`expire_at`), `knowledge_base`, feedback |
| `ops.py` | `FeedbackStore` → backend Firestore, `feedback.jsonl` hanya jadi buffer saat offline |
| `app.py` | `require_admin` di `GET /api/docs` + data `chat_logs`/statistik; tulis `chat_logs` di `/api/chat` dan `/api/chat/stream`; endpoint hapus riwayat; `DELETE /api/docs/{nama}` (dipakai backend); dependency SSO untuk route UI/API pengguna; batas chat per `profile_id` |
| `security.py` | Dependency SSO (`AUTH_VERIFY_URL`, cache 60 dtk) di samping `require_admin` |
| `.env.example` (baru) | Semua env, termasuk `FIREBASE_*`, `AUTH_VERIFY_URL`, `MAIN_WEB_LOGIN_URL` |
| `test_core.py` / `test_sso.py` | A111–A113, B103, B107, B108, B112, B113 dengan Firestore mock |

### Presensi wajah (`Downloads/Fast Face Recognition`)
| File | Perubahan |
|---|---|
| `main.py:634-639` | Perbaikan `match()` |
| `test_match.py` (baru) | Unit test `match()` (di bawah ambang, margin kurang, valid) |
| `config.py` | Alias env `LATE_AFTER` → `jam_terlambat`; nilai jam menunggu konfirmasi |
| `cloud_sync.py` | Koleksi `attendance_logs` + field Zod; kredensial `FIREBASE_*` |
| `dashboard.py` | Filter `kelas` di `/api/data`; SSO di route UI; (opsional) endpoint koreksi manual + `privacy.audit` |
| `test_*.py` | C105, C106, C108, C109, A2, dengan mock |

---

## 6. Keputusan yang dibutuhkan sebelum Fase 2

1. **Sumber kebenaran `chat_logs` / `attendance_logs`:** backend utama sudah menulisnya. Apakah layanan
   tetap menulis ke proyek Firebase sendiri (data ganda), atau backend tetap jadi satu-satunya penulis?
2. **Izin install `firebase-admin`** di repo chatbot.
3. **`AUTH_VERIFY_URL`:** URL, cara token dikirim (cookie / `Authorization: Bearer`), bentuk respons
   (`is_verified`, `role`, `profile_id`, kelas). Nama parameter redirect ke `MAIN_WEB_LOGIN_URL`.
   (Backend punya `GET /api/auth/me`; apakah itu yang dipakai?)
4. **Jam masuk TK** untuk `LATE_AFTER` (sekarang 09:00).
5. **Liveness produksi:** 0,60 (dokumen, `config.json`) atau 0,80 (bawaan kode yang berlaku di Docker)?
6. **Pemetaan wajah → `child_id` / `room_id` / kelas TK-A/TK-B:** layanan wajah hanya tahu nama + NIS.
   Ambil daftar anak dari backend (endpoint apa?) atau simpan kelas saat pendaftaran wajah?
7. **Skema feedback** dan field `expire_at` di `chat_logs`: perlu persetujuan Putra.
8. **Rate limit lewat web utama:** backend meneruskan IP pengunjung (`X-Forwarded-For`), atau batas per `profile_id`?
9. **`GET /api/docs` dikunci token:** backend perlu mengirim `x-admin-token` di `ragChatbot.service.ts:455,588`. Siapa yang mengubah?
10. **Format upload:** chatbot menerima xlsx/pptx/csv/foto, sedangkan dokumen dan skema hanya PDF/DOCX/TXT/MD. Ubah dokumen atau batasi kode?
11. **Embedding (C4) – usulan: tetap file lokal terenkripsi.** Alasan: data biometrik (UU PDP Pasal 4), kunci
    tidak pernah keluar server, dan `cloud_backup.py` sudah menangani hilangnya disk di Railway dengan file
    yang tetap terenkripsi. Pindah ke Firestore tidak menambah fungsi dan memperluas permukaan kebocoran.

## Tidak diperiksa
- Repo `fast-face-recognition` dibaca terarah (config, `match`, liveness, cloud sync, auth, endpoint), tidak baris per baris.
  `dashboard.py` bagian HTML/JS dan `evaluate.py` tidak dibaca penuh.
- Frontend React web utama tidak dibaca; tidak diketahui apakah ia memanggil chatbot langsung dari browser.
- Tidak ada test, emulator Firestore, atau koneksi Firebase yang dijalankan.
