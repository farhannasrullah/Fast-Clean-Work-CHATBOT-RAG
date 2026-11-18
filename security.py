"""
security.py — Hardening Phase 1 untuk app.py (letakkan di folder yang sama dengan app.py)

Isi:
  - require_admin : proteksi endpoint admin dengan header X-Admin-Token
  - RateLimiter   : pembatas request sederhana (in-memory, sliding window), tanpa dependency baru
  - save_document : simpan file upload dengan aman (nama dibersihkan, versi lama diarsipkan, tulis atomik)

.env yang dibutuhkan:
  ADMIN_TOKEN=isi_password_panjang_acak
  TRUST_PROXY=0        # ganti 1 hanya jika app berada di belakang reverse proxy (Nginx/Caddy)

Buat token acak:
  python -c "import secrets; print(secrets.token_urlsafe(24))"
"""

from __future__ import annotations

import os
import re
import secrets
import shutil
import threading
import time
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from fastapi import Header, HTTPException, Request

load_dotenv()  # pastikan .env sudah terbaca sebelum ADMIN_TOKEN dibaca di bawah

ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "")
TRUST_PROXY = os.getenv("TRUST_PROXY", "0") == "1"


# ------------------------------------------------------------
# Autentikasi admin
# ------------------------------------------------------------
def require_admin(x_admin_token: str = Header(default="")) -> None:
    """Dependency FastAPI. Fail-closed: kalau ADMIN_TOKEN belum diset, fitur admin mati."""
    if not ADMIN_TOKEN:
        raise HTTPException(
            status_code=503,
            detail="Fitur admin nonaktif: ADMIN_TOKEN belum diatur di file .env.",
        )
    if not secrets.compare_digest(x_admin_token.encode(), ADMIN_TOKEN.encode()):
        raise HTTPException(status_code=401, detail="Password admin salah.")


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
        key = client_ip(request) if self.per_ip else "global"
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
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        shutil.move(str(target), str(archive_dir / f"{target.stem}.{stamp}{target.suffix}"))

    tmp = target.with_name(target.name + ".tmp")  # ekstensi .tmp tidak ikut di-index
    tmp.write_bytes(data)
    os.replace(tmp, target)
    return name, replaced