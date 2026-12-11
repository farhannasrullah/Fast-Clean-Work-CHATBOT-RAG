# Laporan Sinkronisasi C400/C500 — Chatbot

## Perubahan

| File | Perubahan | Alasan |
|---|---|---|
| `security.py` | SSO guru mengambil `room_id`/`class_group` dari profil terverifikasi; pemetaan `TK-A`/`TK-B` dipakai bila backend hanya mengirim kelas. Room anak tidak memperluas hak guru. | Membawa cakupan kelas dari web utama ke chatbot. |
| `attendance.py` | Guru tanpa kelas pada profil ditolak; semua hasil presensi (Firestore maupun backend) disaring menurut `room_id`. | Mencegah guru membaca data lintas kelas; admin tetap dapat melihat semua kelas dan wali hanya anak tertaut. |
| `test_attendance.py` | Uji kelas A/B, sumber backend, profil tanpa kelas, dan room anak yang berbeda dari kelas guru. | Menutup regresi CBAC. |
| `README.md` | Menjelaskan Firestore chatbot terpisah, penyimpanan dokumen/indeks lokal, fallback umpan balik, dan aktivasi TTL. | Menjelaskan penyimpanan lokal yang tetap dipakai serta langkah deployment. |

## Nilai aktual lintas layanan

| Nilai | Kode saat ini |
|---|---|
| `MATCH_THRESH` / `MATCH_MARGIN` | `0.40` / `0.05` pada presensi wajah; identitas diterima bila kedua syarat terpenuhi. |
| `MIN_FACE_PX` | Kamera utama profil `sedang`: `70 px` (profil `dekat`: `80`, `jauh`: `60`); scan browser: `48 px` pada frame 1280 px. Model liveness pasif: `80 px`; tantangan aktif: `100 px`. |
| Liveness | Nilai repo: mode `pasif`, ambang `0.60`; MiniFASNetV2 + V1SE, rata-rata jendela 8 frame, minimal 3. Mode aktif meminta gerak kepala acak (geleng/angguk); `ganda` mewajibkan keduanya. Untuk CCTV/headless gunakan `pasif`. Variabel runtime production belum disentuh. |
| Batas terlambat | `09:00` untuk murid (`LATE_AFTER`); guru/karyawan memakai jam terpisah. Variabel lingkungan produksi belum diperbarui dari repo. |
| Sampel pendaftaran | CLI: 8 sampel; dashboard web: minimal 3 foto valid. |
| Embedding wajah | `faces_db.enc`, terenkripsi AES-256-GCM di disk layanan; file terenkripsi dapat dicadangkan ke Firestore presensi. Tidak dipindah ke Firestore sebagai embedding terpisah. |
| Peran `openai/gpt-oss-20b` | Model rewrite pertanyaan (`GROQ_REWRITE_MODEL`) dan fallback untuk model jawaban 120B; rantai rewrite berjalan sebelum jawaban RAG. Tidak diubah. |
| Chunk / overlap | 800 / 150 karakter. |
| Ambang cosine | `MIN_SCORE=0.25`; retrieval hibrida memakai cosine dan BM25, reranker opsional. |
| Cache | Jawaban RAG: 1.800 detik (maks. 300 item); metadata gateway web: 15 detik. |
| Batas rate | Chat: 15/menit per pengguna/IP dan 120/menit global; `/api/docs`: 60/menit; umpan balik: 10/menit per IP, 60/menit global. |
| Riwayat chat | Firestore layanan chatbot, koleksi `chat_logs`, `expire_at` default 5 hari; penghapusan manual tersedia. TTL Firestore harus diaktifkan pada proyek agar dokumen benar-benar terhapus. |
| Umpan balik | Firestore `chat_feedback`, retensi bertanda 90 hari; jika Firestore gagal, fallback `logs/feedback.jsonl` belum diputar ulang otomatis saat pulih. |

## Kontrak integrasi

- `GET /api/health`: health/index/Firestore, tanpa data presensi.
- `GET /api/docs`: hanya `x-admin-token`; memuat metadata dokumen, `chat_logs`, dan statistik untuk gateway web.
- `POST /api/chat` dan `POST /api/chat/stream`: token pengguna SSO; pertanyaan presensi dijawab dari sumber data dan tidak diteruskan ke LLM.
- `GET /api/chat/history` dan `DELETE /api/chat/history`: riwayat milik profil pengguna yang sedang masuk.
- Utamakan `GET ATTENDANCE_API_URL?date=YYYY-MM-DD` dengan Bearer pengguna. Firestore layanan presensi hanya fallback; wali dipadankan dengan `child_id`/`nis`, guru difilter dengan `room_id`, dan nama tidak dipakai sebagai ID.

Contoh respons data chatbot untuk gateway: `{ "files": [], "chunks": 0, "state": "ready", "chat_logs": [], "stats": {} }`.

## Ketidaksesuaian dan keputusan tertunda

- Backend Zod belum memiliki skema `chat_feedback`. Chatbot saat ini menulis `rid`, `profile_id`, `rating`, `q`, `a`, `comment`, `timestamp`, dan `expire_at`. Perlu persetujuan Putra/pemilik skema sebelum menyelaraskan field.
- Skema backend `knowledge_base` membatasi `file_format` ke PDF/DOC/DOCX/TXT/MD, sementara upload chatbot juga menerima XLSX/PPTX/CSV/gambar dan menulis `chunk_count`. Skema Zod juga belum mencantumkan `conversation_id`, `rid`, dan `expire_at` tambahan pada `chat_logs`. Belum diubah karena perubahan skema perlu persetujuan.
- TTL Firestore belum diverifikasi/diaktifkan pada proyek produksi. Pengaturan production `LATE_AFTER=09:00` dan `LIVENESS_THRESH=0.60` juga belum disentuh.
- PDF C400 v5/C500 v5 belum dapat dibaca langsung di lingkungan ini; audit bersandar pada `TASK_SINKRONISASI.md`, `KONTRAK_INTEGRASI.md`, dan nilai yang dikonfirmasi pengguna.

## Verifikasi

- `pytest` belum bisa mengumpulkan tes chatbot: interpreter lokal yang tersedia tidak memiliki `fastapi` dan `python-dotenv`. Pengguna menolak pemasangan dependency; tes chatbot belum jalan.
- Tidak ada commit atau push. Worktree berada di branch `integrasi-presensi-id`; branch tidak diganti agar perubahan lokal lintas repo tetap aman.
