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

import base64
import hashlib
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
from urllib.parse import quote, urljoin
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
LOGOUT_COOKIE = "kb_keluar"  # penanda sesi web yang baru dipakai keluar; token bertanda sama tidak masuk otomatis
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
        with urlopen(req, timeout=15) as r:  # server web yang baru bangun bisa >5 detik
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
        or {"TK-A": os.getenv("ROOM_TK_A", "room-kelas-a"),
            "TK-B": os.getenv("ROOM_TK_B", "room-kelas-b")}.get(class_group)
    )
    rooms = set()
    if user.get("role") == "teacher":
        if room_id:
            rooms.add(room_id)
    else:
        rooms = {c["room_id"] for c in data.get("children") or [] if c.get("room_id")}
        if room_id:
            rooms.add(room_id)
    return {"profile_id": str(profile_id), "role": user.get("role", ""),
            "name": profile.get("full_name") or user.get("email") or "",  # ditampilkan di panel akun
            "rooms": sorted(rooms),
            "children": [{"ids": ids, "name": c.get("child_name", "")} for c in data.get("children") or []
                         if (ids := [str(c[k]) for k in ("child_id", "nis") if c.get(k)])]}


def end_web_session(token: str) -> bool:
    """Keluar di web utama juga; tanpa ini halaman login web langsung memasukkan akun yang sama lagi.
    False = web tidak bisa dihubungi, sesi di sana mungkin masih hidup."""
    with _auth_lock:
        _auth_cache.pop(token, None)
    if not (AUTH_VERIFY_URL and token):
        return True
    req = UrlRequest(urljoin(AUTH_VERIFY_URL, "logout"), data=b"", method="POST",
                     headers={"Authorization": f"Bearer {token}"})
    try:
        with urlopen(req, timeout=5):
            return True
    except HTTPError as e:
        return e.code == 401  # token sudah tidak berlaku
    except (OSError, HttpProtocolError):
        return False


def session_mark(token: str) -> tuple[str, bool]:
    """(penanda, web_bisa_mencabut) dari isi JWT. Web lama tidak menaruh "sid": sesinya di browser tetap hidup
    setelah keluar, jadi penandanya akun itu sendiri. Isi token hanya dibaca; keabsahannya diperiksa web."""
    try:
        part = token.split(".")[1]
        body = json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))
        value = str(body.get("sid") or body["userId"])
    except (IndexError, ValueError, KeyError, TypeError, AttributeError):
        return "", False
    return hashlib.sha256(value.encode()).hexdigest()[:24], bool(body.get("sid"))


def verify_token(token: str) -> dict | None:
    """Hasil validasi di-cache maksimal 60 detik (token dicabut tetap ditolak paling lambat 60 detik kemudian)."""
    now = time.monotonic()
    with _auth_lock:
        hit = _auth_cache.get(token)
        if hit and now - hit[0] < AUTH_CACHE_TTL:
            return hit[1]
    user = _fetch_session(token)  # error jaringan (503) tidak di-cache
    with _auth_lock:
        if len(_auth_cache) > 2000:
            _auth_cache.clear()
        _auth_cache[token] = (now, user)
    return user


def login_url(return_to: str, state: str) -> str:
    """Web utama harus kembali ke <redirect>?token=<jwt>&state=<state> (state diteruskan apa adanya)."""
    if not MAIN_WEB_LOGIN_URL:
        return ""
    return f"{MAIN_WEB_LOGIN_URL}?redirect={quote(return_to, safe='')}&state={quote(state, safe='')}"


def request_token(request: Request) -> str:
    auth = request.headers.get("authorization", "")
    return auth[7:].strip() if auth.lower().startswith("bearer ") else request.cookies.get(SESSION_COOKIE, "")


def current_user(request: Request) -> dict | None:
    """Dependency: pengguna SSO (disimpan di request.state.user). SSO mati = None (mode lokal).
    Token tidak ada/tidak valid = 401 dengan login_url supaya UI bisa mengarahkan ke web utama."""
    if not AUTH_VERIFY_URL:
        return None
    token = request_token(request)
    user = verify_token(token) if token else None
    if user is None:
        raise HTTPException(status_code=401, detail={
            "message": "Sesi tidak valid atau kedaluwarsa. Silakan masuk lewat web sekolah.",
            "login_url": str(request.base_url)})  # halaman chat yang mengurus redirect + state
    request.state.user = user
    return user


def is_anonymous(request: Request) -> bool:
    """Chat publik diizinkan dan pengunjung ini tidak membawa token sama sekali."""
    return PUBLIC_CHAT and not request_token(request)


def chat_user(request: Request) -> dict | None:
    """Seperti current_user, tetapi publik boleh lewat. Token yang salah/kedaluwarsa tetap 401."""
    return None if is_anonymous(request) else current_user(request)


# ------------------------------------------------------------
# Autentikasi admin
# ------------------------------------------------------------
def require_admin(request: Request, x_admin_token: str = Header(default="")) -> None:
    """Dependency FastAPI. X-Admin-Token = jalur server-ke-server (backend utama); UI admin memakai SSO role admin.
    Fail-closed: tanpa ADMIN_TOKEN dan tanpa SSO, fitur admin mati."""
    if x_admin_token and ADMIN_TOKEN and secrets.compare_digest(x_admin_token.encode(), ADMIN_TOKEN.encode()):
        return
    if AUTH_VERIFY_URL and not x_admin_token:
        if current_user(request)["role"] != "admin":
            raise HTTPException(status_code=403, detail="Fitur ini hanya untuk admin.")
        return
    if not ADMIN_TOKEN:
        raise HTTPException(status_code=503, detail="Fitur admin nonaktif: ADMIN_TOKEN belum diatur di file .env.")
    raise HTTPException(status_code=401, detail="Token admin salah.")


# ------------------------------------------------------------
# Rate limiting
# ------------------------------------------------------------
def client_ip(request: Request) -> str:
    if TRUST_PROXY:
        # proxy menambahkan IP yang dilihatnya di akhir daftar; entri awal bisa dipalsukan klien
        fwd = request.headers.get("x-forwarded-for", "")
        if fwd:
            return fwd.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


class RateLimiter:
    """Maks `limit` request per `window` detik. per_ip=False -> satu batas untuk seluruh server."""

    def __init__(self, limit: int, window: int = 60, per_ip: bool = True):
        self.limit = limit
        self.window = window
        self.per_ip = per_ip
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def __call__(self, request: Request) -> None:
        user = getattr(request.state, "user", None)  # SSO: batas per pengguna, bukan per IP server backend
        key = ("u:" + user["profile_id"] if user else client_ip(request)) if self.per_ip else "global"
        now = time.monotonic()
        with self._lock:
            q = self._hits[key]
            while q and now - q[0] > self.window:
                q.popleft()
            if len(q) >= self.limit:
                retry = int(self.window - (now - q[0])) + 1
                raise HTTPException(
                    status_code=429,
                    detail=f"Terlalu banyak permintaan. Coba lagi dalam {retry} detik.",
                    headers={"Retry-After": str(retry)},
                )
            q.append(now)
            if len(self._hits) > 5000:  # cegah memori membengkak
                stale = [k for k, d in self._hits.items() if not d or now - d[-1] > self.window]
                for k in stale:
                    del self._hits[k]


# ------------------------------------------------------------
# Penyimpanan dokumen
# ------------------------------------------------------------
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp")
SUPPORTED_EXT = (".txt", ".md", ".pdf", ".docx", ".xlsx", ".pptx", ".csv") + IMAGE_EXT

_ZIP = (b"PK\x03\x04",)   # docx/xlsx/pptx sebenarnya file ZIP
_SIGNATURES = {
    ".pdf": (b"%PDF",),
    ".docx": _ZIP, ".xlsx": _ZIP, ".pptx": _ZIP,
    ".png": (b"\x89PNG\r\n\x1a\n",),
    ".jpg": (b"\xff\xd8\xff",), ".jpeg": (b"\xff\xd8\xff",),
}


def _valid_signature(suffix: str, data: bytes) -> bool:
    """Cocokkan awal isi file dengan ekstensinya (txt/md/csv: tidak ada tanda khusus)."""
    if suffix == ".webp":
        return data[:4] == b"RIFF" and data[8:12] == b"WEBP"
    sigs = _SIGNATURES.get(suffix)
    return True if sigs is None else data.startswith(sigs)


def save_document(data: bytes, filename: str | None, docs_dir: Path, archive_dir: Path) -> tuple[str, bool]:
    """Simpan file. Return (nama_tersimpan, apakah_menggantikan_file_lama).

    - nama dibersihkan dari karakter berbahaya
    - ekstensi divalidasi; isi file harus sesuai ekstensi (PDF = %PDF, docx/xlsx/pptx = ZIP, foto = JPEG/PNG/WEBP)
    - kalau nama sudah ada, versi lama DIPINDAH ke archive_dir (bukan hilang) dengan stempel waktu
    - penulisan atomik: tulis ke file .tmp lalu os.replace, jadi tidak ada file setengah jadi
    Raise ValueError kalau file tidak valid.
    """
    name = re.sub(r"[^\w.\- ]", "_", Path(filename or "").name).strip(" .")
    suffix = Path(name).suffix.lower()
    if not name or suffix not in SUPPORTED_EXT:
        raise ValueError("ekstensi tidak didukung")
    if not data:
        raise ValueError("file kosong")
    if not _valid_signature(suffix, data):
        raise ValueError(f"isi file tidak sesuai ekstensi {suffix}")

    docs_dir.mkdir(parents=True, exist_ok=True)
    target = docs_dir / name
    replaced = target.exists()
    if replaced:
        archive_dir.mkdir(parents=True, exist_ok=True)
        stamp = f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"  # acak: nama sama dalam satu unggahan
        shutil.move(str(target), str(archive_dir / f"{target.stem}.{stamp}{target.suffix}"))

    tmp = target.with_name(target.name + ".tmp")  # ekstensi .tmp tidak ikut di-index
    tmp.write_bytes(data)
    os.replace(tmp, target)
    return name, replaced
