"""
ops.py: pendukung operasional untuk app.py (satu folder dengan app.py dan security.py)

Isi:
  - setup_logging / log_event : log JSON per baris ke layar dan logs/app.log (berputar otomatis)
  - with_retry                : coba ulang panggilan Groq dengan backoff + jitter (hanya error sementara)
  - friendly_error            : error mentah jadi pesan ramah + kode HTTP
  - IndexStatus               : status indexing yang aman dibaca banyak thread
  - FeedbackStore             : simpan umpan balik pengguna ke feedback.jsonl
  - compute_stats             : ringkasan pemakaian untuk dashboard admin
  - faq_upsert / faq_lookup   : dokumen jawaban admin (halaman /admin/perbaiki)

.env opsional:
  LOG_DIR=logs
  LOG_QUESTIONS=1       # 0 = isi pertanyaan tidak dicatat (hanya panjangnya)
  GROQ_TIMEOUT=45       # detik
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
import threading
import time
from collections import Counter, deque
from datetime import datetime, timedelta, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_QUESTIONS = os.getenv("LOG_QUESTIONS", "1") == "1"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ============================================================
# Logging terstruktur
# ============================================================
class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        data = {"ts": _utc_now_iso(), "level": record.levelname, "event": record.getMessage()}
        fields = getattr(record, "fields", None)
        if fields:
            data.update({k: v for k, v in fields.items() if v is not None})
        return json.dumps(data, ensure_ascii=False, default=str)


_logger = logging.getLogger("rag")


def setup_logging(log_dir: Path) -> None:
    if _logger.handlers:
        return
    _logger.setLevel(logging.INFO)
    _logger.propagate = False
    fmt = _JsonFormatter()
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    _logger.addHandler(console)
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(log_dir / "app.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8")
        file_handler.setFormatter(fmt)
        _logger.addHandler(file_handler)
    except OSError as e:  # folder log tidak bisa ditulis: log hanya ke layar
        _logger.warning("log_file_disabled", extra={"fields": {"detail": str(e)}})


def log_event(event: str, level: str = "info", **fields) -> None:
    _logger.log(getattr(logging, level.upper(), logging.INFO), event, extra={"fields": fields})
    if event in STATS_EVENTS:
        stats_buffer.append({"ts": _utc_now_iso(), "event": event, **{k: v for k, v in fields.items() if v is not None}})


def clip_q(text: str, n: int = 200) -> str:
    """Potong pertanyaan untuk log. LOG_QUESTIONS=0 hanya mencatat panjangnya."""
    return text[:n] if LOG_QUESTIONS else f"<{len(text)} karakter>"


# ============================================================
# Retry dengan backoff
# ============================================================
RETRY_STATUS = {408, 409, 425, 429}
_NETWORK_ERRORS = {"APIConnectionError", "APITimeoutError"}


def _is_network_error(e: Exception) -> bool:
    return isinstance(e, (TimeoutError, ConnectionError)) or type(e).__name__ in _NETWORK_ERRORS


def is_retryable(e: Exception) -> bool:
    """Error sementara (jaringan, 429, 5xx) dicoba ulang; 400/401/404 tidak."""
    code = getattr(e, "status_code", None)
    if isinstance(code, int):
        return code in RETRY_STATUS or code >= 500
    # timeout sudah menunggu penuh: langsung pindah model, jangan menunggu selama itu lagi
    return _is_network_error(e) and not (isinstance(e, TimeoutError) or type(e).__name__ == "APITimeoutError")


def _retry_after(e: Exception) -> float | None:
    """Header Retry-After (detik) dari respons error SDK, bila ada."""
    headers = getattr(getattr(e, "response", None), "headers", None)
    if not headers:
        return None
    try:
        value = headers.get("retry-after")
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def with_retry(fn, *, attempts: int = 3, base_delay: float = 0.7, max_delay: float = 6.0,
               label: str = "llm", rid: str = ""):
    for i in range(1, attempts + 1):
        try:
            return fn()
        except Exception as e:
            if i >= attempts or not is_retryable(e):
                raise
            hint = _retry_after(e)
            if hint is not None and hint > max_delay:
                raise  # tunggu terlalu lama: gagal cepat supaya pengguna dapat pesan 429 yang ramah
            wait = (hint if hint is not None else
                    min(max_delay, base_delay * 2 ** (i - 1)) * (0.7 + random.random() * 0.6))
            log_event("retry", level="warning", label=label, rid=rid, attempt=i,
                      error=type(e).__name__, status=getattr(e, "status_code", None), wait_s=round(wait, 2))
            time.sleep(wait)


def friendly_error(e: Exception) -> tuple[int, str]:
    """(kode HTTP, pesan ramah). Detail teknis hanya masuk log."""
    code = getattr(e, "status_code", None)
    if code == 429:
        return 429, "Kak Bina sedang melayani banyak pertanyaan. Coba lagi sebentar ya."
    if code in (401, 403):
        return 500, "Layanan AI sedang bermasalah di sisi pengelola. Mohon hubungi admin sekolah."
    if _is_network_error(e):
        return 503, "Koneksi ke layanan AI sedang bermasalah. Coba lagi sebentar ya."
    return 502, "Maaf, Kak Bina sedang mengalami gangguan. Coba lagi sebentar ya."


# ============================================================
# Status indexing
# ============================================================
class IndexStatus:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._d = {"state": "idle", "message": "", "chunks": 0, "started": None, "finished": None}

    def start(self) -> None:
        with self._lock:
            self._d.update(state="indexing", message="", started=time.time(), finished=None)

    def done(self, chunks: int) -> None:
        with self._lock:
            self._d.update(state="idle", message="", chunks=chunks, finished=time.time())

    def fail(self, message: str) -> None:
        with self._lock:
            self._d.update(state="error", message=message, finished=time.time())

    def snapshot(self) -> dict:
        with self._lock:
            return dict(self._d)


# ============================================================
# Umpan balik pengguna
# ============================================================
class FeedbackStore:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def add(self, rec: dict) -> None:
        line = json.dumps({"ts": _utc_now_iso(), **rec}, ensure_ascii=False)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

    def tail(self, n: int = 50) -> list[dict]:
        with self._lock:
            if not self.path.exists():
                return []
            last: deque[str] = deque(maxlen=n)
            with self.path.open(encoding="utf-8") as f:
                for line in f:
                    last.append(line)
        out = []
        for line in last:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out


# ============================================================
# Statistik dashboard (dari log JSON dan feedback.jsonl)
# ============================================================
COUNTED_EVENTS = {"chat", "cache_hit", "smalltalk", "out_of_scope", "fresh_refused", "chat_error", "empty_answer"}
STATS_EVENTS = COUNTED_EVENTS | {"model_fallback", "quota_skip", "prompt_guard"}  # semua yang dibaca _Tally
stats_buffer: deque[dict] = deque(maxlen=5000)  # dikirim ke Firestore tiap menit (firestore_store.flush_stats)


def _percentile(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def _norm_question(q: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", q.lower())).strip()


# ============================================================
# Dokumen FAQ: jawaban admin untuk pertanyaan yang tidak terjawab / dinilai kurang tepat
# ============================================================
FAQ_NAME = "faq-perbaikan.md"
_ASKED, _DATED = "Juga ditanyakan: ", "Diperbarui: "


def _faq_parts(text: str) -> list[str]:
    return re.split(r"(?m)^(?=#{1,2} )", text)


def _faq_entry(part: str) -> dict:
    question, _, body = part[3:].partition("\n")
    lines = body.strip().splitlines()
    return {"question": question.strip(),
            "answer": "\n".join(x for x in lines if not x.startswith((_ASKED, _DATED))).strip(),
            "asked": [x[len(_ASKED):] for x in lines if x.startswith(_ASKED)]}


def _faq_keys(entry: dict) -> set[str]:
    return {_norm_question(q) for q in [entry["question"], *entry["asked"]]}


def faq_lookup(text: str) -> dict[str, dict]:
    """Pertanyaan (dinormalkan) -> entri, termasuk variasi pertanyaan aslinya."""
    entries = [_faq_entry(p) for p in _faq_parts(text) if p.startswith("## ")]
    return {key: e for e in entries for key in _faq_keys(e)}


def faq_upsert(text: str, question: str, answer: str, asked: str, date: str) -> str:
    """Tambah atau ganti satu tanya-jawab; bagian lain (termasuk tulisan tangan admin) dibiarkan."""
    question = " ".join(question.split()).lstrip("# ")
    answer = re.sub(r"(?m)^[ \t]*#+[ \t]*", "", answer.strip())  # tidak boleh memulai entri baru
    keys = {_norm_question(question), _norm_question(asked)} - {""}
    parts, variants, at = [], [asked], None
    for part in _faq_parts(text or "# Jawaban Sekolah\n"):
        if part.startswith("## "):
            entry = _faq_entry(part)
            if keys & _faq_keys(entry):
                variants += [entry["question"], *entry["asked"]]
                at = len(parts) if at is None else at
                continue
        if part.strip():
            parts.append(part.rstrip() + "\n\n")
    seen, also = {_norm_question(question), ""}, []
    for v in (" ".join(v.split()) for v in variants):
        if _norm_question(v) not in seen:
            seen.add(_norm_question(v))
            also.append(_ASKED + v)
    block = "\n".join([f"## {question}", answer, *also, _DATED + date]) + "\n\n"
    parts.insert(len(parts) if at is None else at, block)
    return "".join(parts).rstrip() + "\n"


def _logged_question(r: dict) -> str | None:
    """Isi pertanyaan dari log; None bila tidak dicatat (formatnya '<n karakter>')."""
    q = r.get("q")
    return q if isinstance(q, str) and not q.startswith("<") else None


def iter_log(log_dir: Path):
    """Baca app.log dan file rotasinya, urut dari lama ke baru."""
    rotated = sorted(log_dir.glob("app.log.*"),
                     key=lambda p: -int(p.suffix[1:]) if p.suffix[1:].isdigit() else 0)
    for path in rotated + [log_dir / "app.log"]:
        if not path.is_file():
            continue
        with path.open(encoding="utf-8", errors="ignore") as f:
            for line in f:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


class _Tally:
    """Penghitung yang diisi satu per satu dari baris log."""

    def __init__(self) -> None:
        self.per_day, self.kinds, self.reasons, self.errors = Counter(), Counter(), Counter(), Counter()
        self.escalated_q, self.asked_q = Counter(), Counter()
        self.by_model, self.fallbacks, self.guard = Counter(), Counter(), Counter()
        self.total_ms: list[float] = []
        self.ttft_ms: list[float] = []
        self.web_ms: list[float] = []
        self.tokens_in = self.tokens_out = 0
        self.n_chat = self.n_escalate = self.n_no_cite = 0

    def add(self, r: dict, ts: datetime, local: timezone) -> None:
        ev = r.get("event")
        q = _logged_question(r)
        is_web = ev == "chat" and r.get("mode") == "web"

        # out_of_scope dari lapisan web/output sudah tercatat sebagai event lain
        if ev in COUNTED_EVENTS and not (ev == "out_of_scope" and r.get("layer") != "input"):
            self.per_day[ts.astimezone(local).strftime("%Y-%m-%d")] += 1
            self.kinds["web" if is_web else ev] += 1
            if q and ev in ("chat", "cache_hit"):
                self.asked_q[_norm_question(q)] += 1

        if ev == "chat" and r.get("model"):
            self.by_model[r["model"]] += 1
        elif ev == "model_fallback":
            self.fallbacks[r.get("model") or "?"] += 1
        elif ev == "quota_skip":
            self.guard["quota_skip"] += 1
        elif ev == "prompt_guard":
            self.guard["checked"] += 1
            if r.get("verdict") == "block":
                self.guard["flagged"] += 1
                self.guard["by_" + str(r.get("by"))] += 1

        if ev == "chat":
            if not is_web:
                self._add_chat(r, q)
            elif r.get("llm_ms") is not None:
                self.web_ms.append(r["llm_ms"])
        elif ev == "chat_error":
            self.errors[str(r.get("status") or r.get("error") or "?")] += 1

    def _add_chat(self, r: dict, q: str | None) -> None:
        self.n_chat += 1
        if r.get("total_ms") is not None:
            self.total_ms.append(r["total_ms"])
        if r.get("ttft_ms") is not None:
            self.ttft_ms.append(r["ttft_ms"])
        self.tokens_in += r.get("prompt_tokens") or 0
        self.tokens_out += r.get("completion_tokens") or 0
        if r.get("escalate"):
            self.n_escalate += 1
            self.reasons[r.get("reason") or "lainnya"] += 1
            if q:
                self.escalated_q[_norm_question(q)] += 1
        if not r.get("cited"):
            self.n_no_cite += 1


def _feedback_summary(feedback: FeedbackStore, since: float) -> dict:
    recent = [f for f in feedback.tail(5000)
              if f.get("ts") and datetime.fromisoformat(f["ts"]).timestamp() >= since]
    down = [f for f in recent if f.get("rating") == "down"]
    return {"up": sum(f.get("rating") == "up" for f in recent), "down": len(down),
            "recent_down": [{"ts": f.get("ts"), "q": f.get("q"), "a": f.get("a"), "comment": f.get("comment")}
                            for f in down[-50:]][::-1]}


def compute_stats(rows, feedback: FeedbackStore, days: int = 7, tz_offset_hours: int = 7) -> dict:
    """Ringkasan N hari terakhir. Pertanyaan yang dialihkan ke admin = daftar dokumen yang perlu dilengkapi."""
    since = datetime.now(timezone.utc).timestamp() - days * 86400
    local = timezone(timedelta(hours=tz_offset_hours))

    t = _Tally()
    for r in rows:
        try:
            ts = datetime.fromisoformat(r["ts"])
        except (KeyError, ValueError, TypeError):
            continue
        if ts.timestamp() >= since:
            t.add(r, ts, local)

    answered = t.n_chat + t.kinds["cache_hit"]
    today = datetime.now(local).date()
    per_day = [{"date": (d := (today - timedelta(days=i)).isoformat()), "count": t.per_day.get(d, 0)}
               for i in range(days - 1, -1, -1)]

    return {
        "days": days,
        "total": sum(t.kinds.values()),
        "per_day": per_day,
        "by_kind": dict(t.kinds),
        "cache_hit_rate": (t.kinds["cache_hit"] / answered) if answered else None,
        "escalation_rate": (t.n_escalate / t.n_chat) if t.n_chat else None,
        "escalation_reasons": dict(t.reasons),
        "no_citation_rate": (t.n_no_cite / t.n_chat) if t.n_chat else None,
        "latency_ms": {"p50": _percentile(t.total_ms, 50), "p95": _percentile(t.total_ms, 95),
                       "ttft_p50": _percentile(t.ttft_ms, 50), "web_p50": _percentile(t.web_ms, 50)},
        "tokens": {"prompt": t.tokens_in, "completion": t.tokens_out},
        "errors": dict(t.errors),
        "by_model": dict(t.by_model),
        "fallbacks": dict(t.fallbacks),
        "guard": dict(t.guard),
        "feedback": _feedback_summary(feedback, since),
        "top_questions": [{"q": q, "n": n} for q, n in t.asked_q.most_common(15)],
        "top_escalated": [{"q": q, "n": n} for q, n in t.escalated_q.most_common(50)],
        "questions_logged": LOG_QUESTIONS,
    }