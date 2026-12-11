# Fast Clean Work Chatbot RAG

## Penyimpanan

Atur kredensial Firestore milik layanan chatbot sendiri melalui variabel `FIREBASE_*` di `.env`; jangan gunakan proyek Firestore backend utama. Metadata dokumen disimpan di `knowledge_base`, riwayat di `chat_logs`, umpan balik di `chat_feedback`, dan ringkasan dasbor di `chat_stats`.

File dokumen asli di `docs/` dan indeks vektor di `.rag_index/` tetap berada di disk layanan. Jika Firestore tidak tersedia, umpan balik masuk ke `logs/feedback.jsonl` sebagai buffer lokal; buffer ini belum dikirim ulang otomatis saat Firestore pulih.

Riwayat chat diberi `expire_at` setelah lima hari. Agar Firestore menghapus dokumen secara otomatis, aktifkan TTL sekali pada proyek chatbot:

```powershell
gcloud firestore fields ttls update expire_at --collection-group=chat_logs --enable-ttl --project=<project-id>
```

`CHAT_RETENTION_DAYS` hanya mengatur waktu kedaluwarsa pada dokumen. Tanpa kebijakan TTL di proyek, dokumen kedaluwarsa disembunyikan oleh aplikasi tetapi tidak dihapus otomatis. Kebijakan 90 hari untuk `chat_feedback` dan `chat_stats` dijelaskan di `firestore_store.py`.

## Integrasi

- Web utama mengelola dokumen melalui `x-admin-token` pada `/api/docs` dan `/api/upload`.
- Login pengguna divalidasi melalui `AUTH_VERIFY_URL`; guru hanya boleh membaca presensi kelas pada profil SSO-nya.
- Utamakan presensi dari backend utama (`ATTENDANCE_API_URL`) agar Bearer SSO dan CBAC backend tetap berlaku. Firestore layanan presensi (`ATTENDANCE_FIREBASE_*`) adalah fallback dan hanya dipadankan memakai `child_id`/`nis`, bukan nama.
