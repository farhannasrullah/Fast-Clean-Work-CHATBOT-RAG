"""
firestore_store.py: Firestore proyek Firebase MILIK CHATBOT (bukan Firestore backend utama).

Koleksi:
  chat_logs       riwayat tanya-jawab per pengguna (skema chatLogModelSchema backend + conversation_id, rid, expire_at)
  chat_feedback   umpan balik jawaban (belum ada di skema backend; field usulan)
  knowledge_base  metadata + isi file dokumen RAG (skema knowledgeBaseModelSchema backend). Isi file di field
                  content_base64 (<= 700 KB) atau subkoleksi chunks/ (file besar); index vektor tetap lokal
  knowledge_archive  versi lama dan dokumen terhapus (bentuk sama dengan knowledge_base), bisa dipulihkan dari /admin
  chat_stats      kejadian untuk statistik dasbor, satu dokumen per hari

.env (kosong semua = Firestore nonaktif, aplikasi tetap jalan dengan penyimpanan lokal):
  FIREBASE_CREDENTIALS=path/serviceAccount.json        ATAU tiga variabel di bawah
  FIREBASE_PROJECT_ID=...  FIREBASE_CLIENT_EMAIL=...  FIREBASE_PRIVATE_KEY="-----BEGIN PRIVATE KEY-----\\n..."
  CHAT_RETENTION_DAYS=5

Hapus otomatis 5 hari: aktifkan TTL policy Firestore pada field expire_at (sekali, di konsol atau):
  gcloud firestore fields ttls update expire_at --collection-group=chat_logs --enable-ttl --project=<id>
  gcloud firestore fields ttls update expire_at --collection-group=chat_feedback --enable-ttl --project=<id>
  gcloud firestore fields ttls update expire_at --collection-group=chat_stats --enable-ttl --project=<id>
"""

from __future__ import annotations

import base64
import os
import threading
import uuid
from datetime import datetime, timedelta, timezone

from google.cloud.firestore_v1 import ArrayUnion
from google.cloud.firestore_v1.base_query import FieldFilter

from ops import log_event, stats_buffer

STATS_DAYS = 90  # sama dengan rentang terpanjang dasbor
RETENTION_DAYS = int(os.getenv("CHAT_RETENTION_DAYS", "5"))
CHAT_LOGS, FEEDBACK, KNOWLEDGE = "chat_logs", "chat_feedback", "knowledge_base"
ARCHIVE, STATS = "knowledge_archive", "chat_stats"
KB_CHUNK = 700_000  # byte per dokumen: base64 ~933 KB, di bawah batas dokumen Firestore 1 MiB

_db = None
_lock = threading.Lock()


def _now() -> datetime:
    return datetime.now(timezone.utc)


def enabled() -> bool:
    return _db is not None or any(os.getenv(k, "").strip() for k in ("FIREBASE_CREDENTIALS", "FIREBASE_PROJECT_ID"))


def client():
    """Klien Firestore, atau None bila kredensial tidak diisi. Bisa diganti di test: firestore_store._db = fake."""
    global _db
    if _db is not None:
        return _db
    if not enabled():
        return None
    with _lock:
        if _db is None:
            _db = connect("", "chatbot")
    return _db


def connect(prefix: str, app_name: str):
    """Klien Firestore dari env <prefix>FIREBASE_*. app_name memisahkan beberapa proyek dalam satu proses."""
    import firebase_admin
    from firebase_admin import credentials, firestore

    try:
        app = firebase_admin.get_app(app_name)
    except ValueError:
        path = os.getenv(f"{prefix}FIREBASE_CREDENTIALS", "").strip()
        cred = credentials.Certificate(path or {
            "type": "service_account", "project_id": os.getenv(f"{prefix}FIREBASE_PROJECT_ID", "").strip(),
            "client_email": os.getenv(f"{prefix}FIREBASE_CLIENT_EMAIL", ""),
            "private_key": os.getenv(f"{prefix}FIREBASE_PRIVATE_KEY", "").replace("\\n", "\n"),
            "token_uri": "https://oauth2.googleapis.com/token"})
        app = firebase_admin.initialize_app(cred, name=app_name)
    return firestore.client(app)


def _safe(event: str, fn, default=None):
    """Firestore gagal tidak boleh mematikan chat; kegagalan dicatat."""
    try:
        db = client()  # kredensial rusak/hilang juga tidak boleh mematikan endpoint
        if db is None:
            return default
        return fn(db)
    except Exception as e:
        log_event(event, level="warning", error=type(e).__name__, detail=str(e)[:200])
        return default


# ---------------- chat_logs ----------------
def log_chat(user: dict, question: str, answer: str, rid: str, conversation_id: str | None) -> str | None:
    chat_id = uuid.uuid4().hex
    now = _now()
    doc = {"chat_id": chat_id, "profile_id": user["profile_id"],
           "room_id": (user.get("rooms") or [None])[0], "category": "UMUM",
           "user_query": question, "ai_response": answer, "timestamp": now.isoformat(),
           "conversation_id": conversation_id or chat_id, "rid": rid,
           "expire_at": now + timedelta(days=RETENTION_DAYS)}
    def run(db):
        db.collection(CHAT_LOGS).document(chat_id).set(doc)
        return chat_id
    return _safe("chat_log_failed", run)


def _alive(row: dict) -> bool:
    """TTL Firestore bisa terlambat atau belum diaktifkan: yang kedaluwarsa tidak boleh ikut terbaca."""
    return "expire_at" not in row or row["expire_at"] > _now()


def chat_history(profile_id: str, limit: int = 200) -> list[dict]:
    def run(db):
        rows = [r for d in db.collection(CHAT_LOGS)
                .where(filter=FieldFilter("profile_id", "==", profile_id)).stream() if _alive(r := d.to_dict())]
        rows.sort(key=lambda r: r.get("timestamp", ""))
        return [{k: r.get(k) for k in ("chat_id", "conversation_id", "user_query", "ai_response", "timestamp")}
                for r in rows[-limit:]]
    return _safe("chat_history_failed", run, [])


def delete_history(profile_id: str, conversation_id: str | None = None) -> int | None:
    """Hapus riwayat milik profile_id (satu percakapan, atau semuanya). Return jumlah, None bila gagal."""
    if not enabled():
        return 0
    def run(db):
        q = db.collection(CHAT_LOGS).where(filter=FieldFilter("profile_id", "==", profile_id))
        if conversation_id:
            q = q.where(filter=FieldFilter("conversation_id", "==", conversation_id))
        n = 0
        for d in q.stream():
            d.reference.delete()
            n += 1
        return n
    return _safe("chat_delete_failed", run)


def recent_chats(limit: int = 200) -> list[dict]:
    """Untuk endpoint data admin (A2): log terbaru semua pengguna, tanpa expire_at."""
    def run(db):
        q = db.collection(CHAT_LOGS).order_by("timestamp", direction="DESCENDING").limit(limit)
        return [{k: v for k, v in r.items() if k != "expire_at"} for d in q.stream() if _alive(r := d.to_dict())]
    return _safe("chat_recent_failed", run, [])


# ---------------- chat_feedback ----------------
class FirestoreFeedback:
    """Antarmuka sama dengan ops.FeedbackStore (add/tail). Firestore utama, file jsonl = buffer saat offline.
    shortcut: isi buffer tidak dikirim ulang otomatis ke Firestore; tambahkan sinkron ulang bila sering offline."""

    def __init__(self, fallback) -> None:
        self.fallback = fallback

    def add(self, rec: dict) -> None:
        now = _now()
        doc = {"timestamp": now.isoformat(), **rec, "expire_at": now + timedelta(days=STATS_DAYS)}
        if _safe("feedback_failed", lambda db: db.collection(FEEDBACK).add(doc) or True) is None:
            self.fallback.add(rec)

    def tail(self, n: int = 50) -> list[dict]:
        def run(db):
            q = db.collection(FEEDBACK).order_by("timestamp", direction="DESCENDING").limit(n)
            return [{"ts": r.get("timestamp"), **r} for r in reversed([d.to_dict() for d in q.stream()])]
        rows = _safe("feedback_read_failed", run)
        return rows if rows is not None else self.fallback.tail(n)


# ---------------- chat_stats (dasbor) ----------------
_flush_lock = threading.Lock()


def flush_stats() -> None:
    """Kirim kejadian statistik ke satu dokumen per hari (UTC): dasbor 7 hari cukup membaca 8 dokumen.
    shortcut: satu dokumen maks 1 MiB (~3.000 kejadian/hari); pecah per jam bila penulisan mulai gagal."""
    if not enabled():
        return
    with _flush_lock:
        by_day: dict[str, list[dict]] = {}
        while stats_buffer:
            row = stats_buffer.popleft()
            by_day.setdefault(row["ts"][:10], []).append(row)
        for day, rows in by_day.items():
            doc = {"rows": ArrayUnion(rows), "expire_at": _now() + timedelta(days=STATS_DAYS + 2)}
            if _safe("stats_flush_failed", lambda db: db.collection(STATS).document(day).set(doc, merge=True) or True) is None:
                stats_buffer.extendleft(reversed(rows))  # dicoba lagi menit berikutnya


def stats_rows(days: int) -> list[dict] | None:
    """Kejadian N hari terakhir. None = Firestore nonaktif/gagal (pemanggil memakai log lokal)."""
    flush_stats()
    ids = [(_now() - timedelta(days=i)).date().isoformat() for i in range(days + 1)]

    def run(db):
        coll = db.collection(STATS)
        return [r for snap in db.get_all([coll.document(i) for i in ids]) if snap.exists
                for r in snap.to_dict().get("rows", [])]
    return _safe("stats_read_failed", run)


# ---------------- knowledge_base ----------------
def _doc_id(name: str) -> str:
    return name.replace("/", "_")


def _drop_chunks(ref) -> None:
    for d in ref.collection("chunks").stream():
        d.reference.delete()


def kb_upsert(name: str, data: bytes, profile_id: str, status: str = "Menunggu Konfirmasi",
              coll: str = KNOWLEDGE) -> bool:
    """Metadata + isi file. False = Firestore aktif tetapi gagal menyimpan. Potongan ditulis dulu, dokumen utama terakhir: dokumen utama ada = file lengkap."""
    fmt = os.path.splitext(name)[1].lstrip(".").upper()
    doc_id = _doc_id(name)
    doc = {"doc_id": doc_id, "profile_id": profile_id, "file_name": name,
           "file_url": f"docs/{name}", "storage_path": f"firestore:{coll}/{doc_id}", "file_size_bytes": len(data),
           "file_format": fmt or "TXT", "category": "umum",
           "embedding_status": status, "uploaded_at": _now().isoformat(), "chunk_count": 0}

    def run(db):
        ref = db.collection(coll).document(doc_id)
        _drop_chunks(ref)                                   # versi lama bisa punya potongan lebih banyak
        if len(data) <= KB_CHUNK:
            doc["content_base64"] = base64.b64encode(data).decode("ascii")
        else:
            parts = [data[i:i + KB_CHUNK] for i in range(0, len(data), KB_CHUNK)]
            for i, part in enumerate(parts):
                ref.collection("chunks").document(f"{i:04d}").set(
                    {"i": i, "data": base64.b64encode(part).decode("ascii")})
            doc["chunk_count"] = len(parts)
        ref.set(doc)
        return True
    return _safe("kb_write_failed", run) is not None or not enabled()


def kb_list(coll: str = KNOWLEDGE) -> list[dict] | None:
    """Nama, ukuran, dan waktu tiap dokumen (tanpa isi). None = tidak bisa dibaca (atau Firestore nonaktif)."""
    fields = ["file_name", "file_size_bytes", "uploaded_at"]

    def run(db):
        rows = [d.to_dict() for d in db.collection(coll).select(fields).stream()]
        return [{k: r.get(k) for k in fields} for r in rows if r.get("file_name")]
    return _safe("kb_list_failed", run)


def kb_read(name: str, coll: str = KNOWLEDGE) -> bytes | None:
    """Isi file dari Firestore (untuk pemulihan dokumen). None bila tidak ada / Firestore mati."""
    def run(db):
        ref = db.collection(coll).document(_doc_id(name))
        snap = ref.get()
        if not snap.exists:
            return None
        d = snap.to_dict()
        if not d.get("chunk_count"):
            return base64.b64decode(d.get("content_base64") or "")
        parts = sorted((c.to_dict() for c in ref.collection("chunks").stream()), key=lambda c: c["i"])
        if len(parts) != d["chunk_count"]:
            raise ValueError(f"potongan {name} tidak lengkap ({len(parts)}/{d['chunk_count']})")
        return b"".join(base64.b64decode(c["data"]) for c in parts)
    return _safe("kb_read_failed", run)


def kb_mark_synced(names: list[str]) -> None:
    def run(db):
        for n in names:
            db.collection(KNOWLEDGE).document(_doc_id(n)).set({"embedding_status": "Tersinkronisasi"}, merge=True)
    _safe("kb_write_failed", run)


def kb_delete(name: str, coll: str = KNOWLEDGE) -> bool:
    def run(db):
        ref = db.collection(coll).document(_doc_id(name))
        _drop_chunks(ref)
        ref.delete()
        return True
    return _safe("kb_write_failed", run) is not None or not enabled()
