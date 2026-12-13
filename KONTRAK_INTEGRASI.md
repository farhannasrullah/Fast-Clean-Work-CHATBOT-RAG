# Kontrak Integrasi: Web Utama, Chatbot, Presensi Wajah

Acuan sisi web utama: `origin/main`, `backend/src/services/aiMicroservices.gateway.ts` (diperiksa 26 November 2026).
Belum diuji terhadap server yang benar-benar berjalan.

```
Web utama (backend) --x-admin-token--> Chatbot   lokal :8000
        |  '------------X-Pin--------> Presensi  lokal :8001
        <--- GET /api/auth/me (cek token pengguna) --- keduanya
Chatbot --- baca presensi ---> backend /api/attendance dan/atau Firestore presensi
```

Tiap layanan berdiri sendiri dan hanya berkomunikasi lewat HTTP (kecuali baca Firestore presensi di atas).

## 1. Variabel environment yang harus berpasangan

| Web utama (backend) | Chatbot | Presensi wajah |
|---|---|---|
| `FAST_RAG_URL` | alamat chatbot | – |
| `FAST_RAG_ADMIN_TOKEN` | `ADMIN_TOKEN` (nilai sama) | – |
| `FAST_FACE_API_URL` | – | alamat presensi |
| `FAST_FACE_ADMIN_PIN` | – | `ADMIN_PIN` (nilai sama) |
| URL publik `/api/auth/me` | `AUTH_VERIFY_URL` | `AUTH_VERIFY_URL` |
| URL halaman login web | `MAIN_WEB_LOGIN_URL` | `MAIN_WEB_LOGIN_URL` |
| URL publik `/api/attendance` | `ATTENDANCE_API_URL` (opsional) | – |

Lokal: jalankan presensi dengan `python dashboard.py --port 8001` (bawaannya 8000, bentrok dengan chatbot).
Presensi tidak membaca file `.env` sendiri; isi variabelnya di shell atau di panel hosting.

## 2. Endpoint chatbot

| Endpoint | Auth | Balasan |
|---|---|---|
| `GET /api/health` | – | `{status, index, firestore, chunks}`; 503 bila rusak |
| `GET /api/docs?limit=200&days=7` | `x-admin-token` | `{files[], file_info[{name,size,modified}], chunks, state, unreadable[], partial{nama: halaman}, chat_logs[], stats}`; `modified` dalam WIB; `chat_logs` dan `stats` di-cache 10 menit. `stats.top_escalated` dan `stats.feedback.recent_down` memuat maks 50 entri; `recent_down` kini berisi `a` (jawaban yang dinilai). Untuk cek kesehatan pakai `/api/health` |
| `GET /api/docs/{nama}` | `x-admin-token` | file asli |
| `POST /api/upload` (multipart `files`) | `x-admin-token` | 202 `{saved[], replaced[], skipped[], indexing:true}` |
| `POST /api/upload?sync=1` | `x-admin-token` | menunggu index maks 40 dtk: 200 `indexing:false` (selesai; `unreadable[]` = file tersimpan tetapi isinya tidak terbaca), 202 `indexing:true` (belum selesai), 500 (index gagal) |
| `DELETE /api/docs/{nama}` | `x-admin-token` | 202 `{deleted, indexing:true}`; file dipindah ke arsip |
| `GET /api/archive` | `x-admin-token` | `[{file_name, file_size_bytes, uploaded_at}]`: versi lama dan dokumen terhapus |
| `POST /api/archive/{nama}/restore` | `x-admin-token` | 202 `{restored, indexing:true}` |
| `DELETE /api/archive/{nama}` | `x-admin-token` | `{deleted}`; permanen |
| `POST /api/chat` | lihat bagian 4 | `{answer, sources[], escalate, wa_url, rid, ...}` |
| `POST /api/chat/stream` | sama | SSE: `meta`, `delta`, `final`, `error` |
| `DELETE /api/chat/history` | sesi/Bearer SSO | `{deleted}`; 503 bila Firestore gagal (riwayat belum terhapus) |
| `GET /api/me` | sesi/Bearer SSO | `{sso, user: {name, role} \| null}` (panel akun); `null` = tamu/mode lokal; 401 + `login_url` bila login wajib dan belum masuk |
| `POST /logout` | – | hapus sesi chatbot saja; ditolak dari situs lain |

Isi `chat_logs[]`: `chat_id, profile_id, room_id, category, user_query, ai_response, timestamp, conversation_id, rid`.

Batas per IP: `/api/docs` 60/menit; unggah dan hapus 10/menit (berlaku juga untuk backend, jadi sinkron lebih dari
10 file sekaligus akan kena 429); chat 15/menit per pengguna. Unggah atau hapus saat index berjalan dibalas 409.

## 3. Endpoint presensi wajah

| Endpoint | Auth | Balasan |
|---|---|---|
| `GET /healthz` | – | health check hosting |
| `GET /api/info` | – | status PIN, mode edit, CCTV (dipakai gateway sebagai health) |
| `GET /api/data?date=YYYY-MM-DD&kelas=TK-A` | `X-Pin` atau Bearer SSO | `{date, kelas, registered, present[{nama,jam,status,pulang,peran,...}], late, absent[], pct, trend[], work_days, recap[], updated}` |
| `POST /api/attendance/koreksi` | PIN, atau SSO admin/guru kelasnya | body `{tanggal, nama, status: HADIR\|TERLAMBAT\|IZIN\|MENUNGGU, alasan}` |
| `POST /api/guru/sync` | `Authorization: Bearer <GURU_SYNC_TOKEN>` (min. 16 karakter) | body `{akun: [...], replace: false}`; bentuk akun lihat `akun.py` di repo presensi |

## 4. Login (SSO)

1. Layanan AI mengarahkan ke `<MAIN_WEB_LOGIN_URL>?redirect=<url-kembali>&state=<acak>`.
2. Setelah login, web utama mengarahkan ke `<url-kembali>?token=<jwt>&state=<sama>`.
3. Layanan AI memanggil `GET AUTH_VERIFY_URL` dengan `Authorization: Bearer <jwt>` dan mengharapkan
   `{success, data: {user: {user_id, email, role, is_verified}, profile: {profile_id, full_name}, children: [{room_id, child_id, nis, child_name}]}}`.
   Nama panel akun: `full_name`, bila kosong `email`. Presensi wali murid butuh `child_id` dan/atau `nis`.
   `role` yang dikenali: `admin`, `teacher`, dan yang berawalan `parent` atau `wali`.

Web utama harus memeriksa bahwa `redirect` termasuk daftar alamat layanan AI sebelum menempelkan token.

`/api/chat` saat SSO aktif:
- Dengan `Authorization: Bearer <token pengguna>`: riwayat dan batas 15/menit per pengguna (disarankan).
- Tanpa token: ditolak 401, kecuali chatbot diisi `PUBLIC_CHAT=1`. Dalam mode itu semua pengguna web utama berbagi
  satu batas 15/menit (satu IP backend) dan tidak mendapat data presensi.

## 5. Status web utama (Putra)

Diperiksa 13 Desember 2026: web utama, chatbot, dan presensi wajah dijalankan bersama (salinan lokal, data uji,
Firestore tiruan). Belum diperiksa di produksi.

- [x] `x-admin-token`: unggah dan daftar dokumen dari web utama sampai ke chatbot, hapus juga.
- [x] Token pengguna diteruskan ke `/api/chat`, `/api/chat/history` (baca dan hapus).
- [x] Presensi lewat chat: wali hanya anaknya, guru dan admin semua kelas. Guru hanya bisa **mengubah** kelas yang diampu.
- [x] Koreksi di web atau di dashboard wajah terbaca di ketiganya.
- [x] Daftar dokumen di web utama menampilkan ukuran dan waktu dokumen chatbot (`file_info` di `/api/docs`).
- [ ] Login `redirect` + `state` (`POST /api/auth/sso/authorize`): belum diuji ujung ke ujung.
- [ ] Sinkron profil (`GET`/`PUT /api/profile`) dan akun guru (`POST /api/guru/sync`): belum diuji bersama.
- [x] `room_id` kelas: `room-kelas-a`, `room-kelas-b` (sesuai data seed backend dan bawaan presensi).

## 6. Identitas presensi lintas layanan

Bila catatan web utama dan Firestore presensi wajah berbeda, web utama yang dipakai, kecuali koreksi manual dari
dashboard wajah yang `timestamp`-nya lebih baru (aturan yang sama dengan web utama). Catatan yang sengaja
dikosongkan di web tidak dihidupkan lagi.

Presensi Wajah menulis attendance_logs.child_id memakai NIS. Web utama mencocokkan catatan presensi hanya dengan ID anak atau NIS yang unik, lalu mengembalikan child_id kanonis web beserta nis dan child_name. Wali difilter memakai ID anak atau NIS (guru dan admin membaca semua kelas); nama hanya untuk tampilan, bukan pencocokan identitas.

Chatbot sebaiknya memakai ATTENDANCE_API_URL ke endpoint GET /api/attendance agar token Bearer pengguna dan pembatasan akses web utama tetap berlaku. Cadangan Firestore chatbot juga harus memeriksa child_id atau nis. Ringkasan GET /api/data tidak boleh dipasangkan ke data anak lewat nama; panggilan server-ke-server dengan X-Pin valid menyertakan `present[].id` dari registri wajah, sedangkan respons SSO pengguna tetap tanpa NIS.
