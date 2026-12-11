"""
security.py — Hardening Phase 1 untuk app.py (letakkan di folder yang sama dengan app.py)

Isi:
  - current_user  : SSO lewat API backend utama (AUTH_VERIFY_URL), cache 60 detik
  - require_admin : endpoint admin: header X-Admin-Token (server-ke-server) ATAU pengguna SSO ber-role admin
  - RateLimiter   : pembatas request sederhana (in-memory, sliding window), tanpa dependency baru
  - save_document : simpan file upload dengan aman (nama dibersihkan, versi lama diarsipkan, tulis atomik)

.env yang dibutuhkan:
  ADMIN_TOKEN=isi_password_panjang_acak
  TRUST_PROXY=0        # ganti 1 hanya jika app berada di belakang reverse proxy (Nginx/Caddy)
  AUTH_VERIFY_URL=https://<backend>/api/auth/me   # kosong = SSO mati (mode lokal/dev, chat publik)
  MAIN_WEB_LOGIN_URL=https://<web-utama>/login    # tujuan redirect bila sesi tidak valid (?redirect=<url>)

Buat token acak:
  python -c "import secrets; print(secrets.token_urlsafe(24))"
"""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import threading
import time
from collections import defaultdict, deque
from datetime import datetime
from http.client import HTTPException as HttpProtocolError
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request as UrlRequest, urlopen

from dotenv import load_dotenv
from fastapi import Header, HTTPException, Request

load_dotenv()  # pastikan .env sudah terbaca sebelum ADMIN_TOKEN dibaca di bawah

ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "")
TRUST_PROXY = os.getenv("TRUST_PROXY", "0") == "1"
AUTH_VERIFY_URL = os.getenv("AUTH_VERIFY_URL", "").strip()
MAIN_WEB_LOGIN_URL = os.getenv("MAIN_WEB_LOGIN_URL", "").strip()
if "<" in AUTH_VERIFY_URL + MAIN_WEB_LOGIN_URL:  # placeholder .env.example tersalin apa adanya
    print("[!] AUTH_VERIFY_URL / MAIN_WEB_LOGIN_URL masih berisi contoh <...>; SSO dimatikan.")
    AUTH_VERIFY_URL = MAIN_WEB_LOGIN_URL = ""
PUBLIC_CHAT = os.getenv("PUBLIC_CHAT", "0") == "1"  # 1 = tanpa login boleh tanya dokumen, tanpa data presensi
SESSION_COOKIE = "kb_session"
STATE_COOKIE = "kb_sso_state"  # nilai acak sebelum ke login; token yang kembali wajib membawa state yang sama
AUTH_CACHE_TTL = 60.0


# ------------------------------------------------------------
# SSO lewat backend utama
# ------------------------------------------------------------
_auth_cache: dict[str, tuple[float, dict | None]] = {}
_auth_lock = threading.Lock()


def _fetch_session(token: str) -> dict | None:
    """GET AUTH_VERIFY_URL dengan Bearer token. None = token tidak valid/kedaluwarsa/dicabut/belum diverifikasi."""
    req = UrlRequest(AUTH_VERIFY_URL, headers={"Authorization": f"Bearer {token}", "Accept": "application/json"})
    try:
        with urlopen(req, timeout=5) as r:
            body = json.loads(r.read().decode("utf-8"))
    except HTTPError as e:
        if e.code in (401, 403):
            return None
        raise HTTPException(status_code=503, detail="Layanan login sedang bermasalah. Coba lagi sebentar.")
    except (OSError, HttpProtocolError, ValueError):  # termasuk timeout, DNS, dan koneksi putus di tengah
        raise HTTPException(status_code=503, detail="Layanan login tidak bisa dihubungi. Coba lagi sebentar.")
    data = body.get("data", body) if isinstance(body, dict) else None
    user = data.get("user") if isinstance(data, dict) else None
    profile = (data.get("profile") or {}) if user else {}
    profile_id = (profile.get("profile_id") or user.get("user_id")) if user else None
    if not profile_id:  # balasan rusak = backend bermasalah, bukan sesi habis
        raise HTTPException(status_code=503, detail="Layanan login sedang bermasalah. Coba lagi sebentar.")
    if not user.get("is_verified"):
        return None
    class_group = profile.get("class_group") or user.get("class_group") or data.get("class_group")
    room_id = (
        profile.get("room_id")
        or user.get("room_id")
        or data.get("room_id")
        or {"TK-A": "room-kelas-a", "TK-B": "room-kelas-b"}.get(class_group)
    )
    rooms = set()
    if user.get("role") == "teacher":
        if room_id:
            rooms.add(room_id)
    else:
        rooms = {c["room_id"] for c in data.get("children") or [] if c.get("room_id")}
        if room_id:
            rooms.add(room_id)