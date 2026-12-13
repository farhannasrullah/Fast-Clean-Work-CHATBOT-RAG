"""
attendance.py: menjawab pertanyaan presensi dari data, tanpa LLM dan tanpa cache.

Akses: orang tua hanya anaknya, guru dan admin semua murid, publik tidak mendapat data.
Sumber (isi salah satu atau keduanya; kosong semua = fitur mati, pertanyaan dijawab dari dokumen seperti biasa):
  ATTENDANCE_FIREBASE_CREDENTIALS atau ATTENDANCE_FIREBASE_PROJECT_ID/_CLIENT_EMAIL/_PRIVATE_KEY
      Firestore milik layanan presensi wajah (koleksi ATTENDANCE_COLLECTION, bawaan attendance_logs)
  ATTENDANCE_API_URL   GET backend utama, mis. https://<backend>/api/attendance (token pengguna diteruskan)
Bila dua-duanya diisi, catatan backend menimpa Firestore (koreksi manual dilakukan di sana).
"""

from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from urllib.request import Request, urlopen

from google.cloud.firestore_v1.base_query import FieldFilter

import firestore_store as fs
from ops import log_event

API_URL = os.getenv("ATTENDANCE_API_URL", "").strip()
COLLECTION = os.getenv("ATTENDANCE_COLLECTION", "attendance_logs")
HEADER = "**Data presensi**"  # penanda: balasan berawalan ini dibuang dari riwayat sebelum ke LLM
WIB = timezone(timedelta(hours=7))
MONTHS = ["januari", "februari", "maret", "april", "mei", "juni", "juli",
          "agustus", "september", "oktober", "november", "desember"]
DAYS = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
STATUS = {"HADIR": "Hadir", "TERLAMBAT": "Terlambat", "IZIN": "Izin", "MENUNGGU": "Menunggu verifikasi"}

_db = None


def _configured_firestore() -> bool:
    return _db is not None or any(os.getenv(k, "").strip() for k in
                                  ("ATTENDANCE_FIREBASE_CREDENTIALS", "ATTENDANCE_FIREBASE_PROJECT_ID"))


# ---------------- apakah pertanyaan meminta data presensi ----------------
# shortcut: pengenalan berbasis kata kunci; lanjutan hanya yang berisi tanggal saja ("kalau kemarin?").
# Ganti dengan klasifikasi LLM bila banyak pertanyaan yang lolos
_TOPIC = re.compile(r"\b(absen\w*|presensi\w*|kehadiran\w*|hadir|terlambat|telat)\b")
_OWN = re.compile(r"\b(anakku|anak (?:saya|kami)|ananda|(?:putra|putri) (?:saya|kami))\b")
_DATA = re.compile(r"\b(siapa|rekap|daftar|berapa (?:anak|murid|siswa|orang|yang)|hari ini|kemarin|tadi|"
                   r"sudah|belum|tanggal|minggu ini|data)\b")
_GENERAL = re.compile(r"\b(cara|aturan|ketentuan|syarat|batas|kebijakan|prosedur|sistem|wajib|acara|rapat|"
                      r"undangan|besok|lusa)\b")
_ACTION = re.compile(r"\b(datang|masuk|pulang)\b")
# "sudah"/"jam berapa" saja tidak cukup: "anak saya sudah 4 tahun, bisa masuk TK?" adalah soal pendaftaran
_WHEN = re.compile(r"\b(?:hari ini|kemarin|tadi|(?:sudah|belum) (?:datang|pulang)|sudah masuk(?: belum)?\W*$)")


def asks_data(question: str) -> bool:
    q = question.lower()
    if _GENERAL.search(q):
        return False
    own = bool(_OWN.search(q))
    if _TOPIC.search(q):
        return own or bool(_DATA.search(q))
    return own and bool(_ACTION.search(q)) and bool(_WHEN.search(q))


_PERIOD = re.compile(rf"hari ini|kemarin(?: lusa)?|(?:minggu|bulan) (?:ini|lalu|kemarin)|"
                     rf"(?:tanggal )?\d{{1,2}}(?: (?:{'|'.join(MONTHS)})(?: \d{{4}})?|/\d{{1,2}}(?:/\d{{4}})?)|"
                     rf"tanggal \d{{1,2}}|\d{{4}}-\d{{2}}-\d{{2}}")
# hari atau bulan singkat yang belum didukung: tanya ulang, jangan dijawab dengan hari ini
_OTHER_DAY = re.compile(r"\b(?:senin|selasa|rabu|kamis|jum'?at|sabtu|ahad|hari minggu)\b|"
                        r"\b\d{1,2} ?(?:jan|feb|mar|apr|jun|jul|agu|agt|sep|okt|nov|des)\b")
# kata pertanyaan, bukan nama anak. "Hari"/"Putri" tetap nama, kecuali dalam frasa umum di bawahnya
_NOT_NAMES = {"ini", "data", "anak", "siapa"}
_GENERIC = re.compile(r"\b(?:per|tiap|setiap) hari\b|\bhari (?=kemarin|tadi|itu)|\bputra[ /-]*(?:dan |atau )?putri\b")
_FILLER = {"kalau", "kalo", "terus", "lalu", "dan", "yang", "bagaimana", "gimana", "dengan", "untuk", "nah", "ya"}


def _is_follow_up(question: str, history: list[dict]) -> bool:
    """Tepat setelah balasan presensi, pertanyaan yang isinya hanya periode (+ kata sambung)."""
    if not (history and history[-1]["role"] == "assistant" and HEADER in history[-1]["content"]):
        return False
    rest, found = _PERIOD.subn(" ", question.lower())
    return bool(found) and set(re.findall(r"\w+", rest)) <= _FILLER


def parse_dates(question: str, today: date) -> list[str] | None:
    """Tanggal yang diminta (ISO). None = periode tidak didukung, jangan diam-diam dijawab dengan hari ini."""
    q = question.lower()
    if re.search(r"\bbulan\b|semester|\btahun\b|minggu (?:lalu|kemarin|depan)|kemarin lusa|\d+ hari", q):
        return None
    if "minggu ini" in q:
        monday = today - timedelta(days=today.weekday())
        return [(monday + timedelta(days=i)).isoformat() for i in range(today.weekday() + 1)]
    try:
        if m := re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", q):
            return [date(int(m[1]), int(m[2]), int(m[3])).isoformat()]
        if m := re.search(rf"\b(\d{{1,2}}) ({'|'.join(MONTHS)})(?: (\d{{4}}))?", q):
            return [date(int(m[3] or today.year), MONTHS.index(m[2]) + 1, int(m[1])).isoformat()]
        if m := re.search(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{4}))?\b", q):
            return [date(int(m[3] or today.year), int(m[2]), int(m[1])).isoformat()]
    except ValueError:
        return None
    if re.search(r"tanggal \d", q):
        return None
    if not re.search(r"hari ini|kemarin|tadi", q) and _OTHER_DAY.search(q):
        return None
    return [(today - timedelta(days=1) if "kemarin" in q else today).isoformat()]


# ---------------- sumber data ----------------
def _from_firestore(dates: list[str]) -> list[dict]:
    global _db
    if _db is None:
        _db = fs.connect("ATTENDANCE_", "attendance")
    return [d.to_dict() for day in dates
            for d in _db.collection(COLLECTION).where(filter=FieldFilter("date", "==", day)).stream()]


def _from_api(dates: list[str], token: str) -> list[dict]:
    def fetch(day: str) -> list[dict]:
        req = Request(f"{API_URL}?date={day}",
                      headers={"Authorization": f"Bearer {token}", "Accept": "application/json"})
        with urlopen(req, timeout=8) as r:
            logs = json.loads(r.read().decode("utf-8"))["data"]["logs"]
        if not isinstance(logs, list) or any(not isinstance(row, dict) for row in logs):
            raise ValueError("Respons presensi tidak valid")
        return logs

    with ThreadPoolExecutor(max_workers=len(dates)) as pool:  # "minggu ini": 7 x 8 detik bila berurutan
        return [row for rows in pool.map(fetch, dates) for row in rows]


def _ids(row: dict) -> list[str]:
    return [str(v) for v in (row.get("nis"), row.get("child_id")) if v not in (None, "", "-")]


def _time(value) -> datetime | None:
    try:
        t = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=WIB)


def _face_correction_wins(face: dict, web: dict) -> bool:
    """Sama dengan web utama: koreksi dashboard wajah yang lebih baru menang, kecuali web sengaja mengosongkan."""
    if not face.get("is_manual_verified") or (web.get("status") == "MENUNGGU"
                                              and web.get("snapshot_url") == "manual-override"):
        return False
    a, b = _time(face.get("timestamp")), _time(web.get("timestamp"))
    return bool(a and b and a > b)


def _gather(dates: list[str], token: str) -> tuple[list[dict], dict[str, bool]]:
    """Gabungan semua sumber (backend terakhir = menimpa) + status tiap sumber yang dicoba."""
    sources = {}
    if _configured_firestore():
        sources["firestore"] = lambda: _from_firestore(dates)
    if API_URL and token:
        sources["backend"] = lambda: _from_api(dates, token)
    merged: dict[tuple, dict] = {}
    ok: dict[str, bool] = {}
    for name, fetch in sources.items():
        try:
            rows = fetch()
        except Exception as e:
            log_event("attendance_source_failed", level="warning", source=name, error=type(e).__name__)
            ok[name] = False
            continue
        ok[name] = True
        for row in rows:
            ids = _ids(row)
            if not ids:
                continue
            day = row.get("date")
            key = next(((day, i) for i in ids if (day, i) in merged), (day, ids[0]))
            old = merged.get(key, {})
            new = {k: v for k, v in row.items() if v not in (None, "", "-")
                   or (name == "backend" and k in ("check_in_time", "check_out_time") and v is None)}
            if name == "backend" and _face_correction_wins(old, row):
                new.pop("status", None)
                hadir = old.get("status") in ("HADIR", "TERLAMBAT")
                for k in ("check_in_time", "check_out_time"):   # koreksi hadir tidak membawa jam: jam web dipakai
                    if not hadir or new.get(k) is None:
                        new.pop(k, None)
            merged[key] = {**old, **new}
    # MENUNGGU tanpa jam masuk = dikosongkan guru di backend ("Belum Tercatat")
    return [r for r in merged.values() if r.get("status") != "MENUNGGU" or r.get("check_in_time")], ok


# ---------------- jawaban ----------------
def _clean(name: str) -> str:
    return " ".join(re.sub(r"[\[\]<>*_`|]", " ", str(name)).split())


def _name(row: dict) -> str:
    return _clean(row.get("child_name") or row.get("nama") or row.get("child_id"))


def _clock(value) -> str:
    """'07:05:00' atau ISO (UTC dari backend) -> '07:05' WIB."""
    value = str(value)
    if "T" in value:
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(WIB).strftime("%H:%M")
        except ValueError:
            return value
    return value[:5]


def _line(name: str, row: dict) -> str:
    parts = [STATUS.get(row.get("status"), "Tercatat")]
    if row.get("status") == "IZIN":  # jam pindaian lama tidak relevan untuk anak yang dicatat izin
        return f"- {name}: {parts[0]}"
    if row.get("check_in_time"):
        parts.append(f"masuk {_clock(row['check_in_time'])}")
    if row.get("check_out_time"):
        parts.append(f"pulang {_clock(row['check_out_time'])}")
    return f"- {name}: {' · '.join(parts)}"


def _day_label(iso: str) -> str:
    d = date.fromisoformat(iso)
    return f"{DAYS[d.weekday()]}, {d.day} {MONTHS[d.month - 1].title()} {d.year}"


def _say(*lines: str) -> str:
    return "\n".join([HEADER, "", *lines])


def reply(question: str, user: dict | None, token: str, today: date | None = None,
          history: list[dict] | None = None) -> str | None:
    """Balasan presensi, atau None bila bukan pertanyaan data presensi (lanjut ke RAG)."""
    if not (API_URL or _configured_firestore()):
        return None
    if not (asks_data(question) or _is_follow_up(question, history or [])):
        return None
    if user is None:
        return _say("Data kehadiran hanya untuk orang tua dan guru yang sudah masuk. "
                    "Silakan [masuk dengan akun sekolah](/?masuk=1).")
    role = str(user.get("role", ""))
    staff = role in ("teacher", "admin")
    if not staff and not role.startswith(("parent", "wali")):
        return _say("Akun ini tidak punya akses ke data kehadiran.")
    children = [] if staff else user.get("children") or []
    if not staff and not children:
        return _say("Akun Anda belum terhubung dengan data anak. Silakan hubungi admin sekolah.")
    today = today or datetime.now(WIB).date()
    dates = parse_dates(question, today)
    if dates is None:
        return _say("Saya baru bisa menampilkan hari ini, kemarin, minggu ini, atau satu tanggal "
                    "(contoh: tanggal 25 november).")
    rows, ok = _gather(dates, token)
    if not any(ok.values()):
        return _say("Data kehadiran belum bisa diambil. Silakan coba lagi sebentar.")
    q = question.lower()
    late_only = bool(re.search(r"\b(telat|terlambat)\b", q))
    out: list[str] = []
    if staff:
        words = set(re.findall(r"\w{3,}", _PERIOD.sub(" ", _GENERIC.sub(" ", q)))) - _NOT_NAMES  # "3 april" bukan nama
        named = {_name(r) for r in rows if words & set(_name(r).lower().split())}
        for day in dates:
            found = sorted((r for r in rows if r.get("date") == day and (not named or _name(r) in named)
                            and (not late_only or r.get("status") == "TERLAMBAT")), key=_name)
            label = "terlambat" if late_only else "tercatat"
            out += [f"**{_day_label(day)}**: {len(found)} {label}", *(_line(_name(r), r) for r in found), ""]
        if re.search(r"\bbelum\b", q):
            out.append("Daftar ini hanya berisi murid yang sudah tercatat; yang belum absen tidak muncul.")
    else:
        for day in dates:
            out.append(f"**{_day_label(day)}**")
            for child in children:
                mine = [r for r in rows if r.get("date") == day and set(_ids(r)) & set(child["ids"])]
                name = _clean(child.get("name") or (_name(mine[0]) if mine else "Ananda"))
                out += [_line(name, r) for r in mine] or [f"- {name}: belum ada catatan absen"]
            out.append("")
    if not all(ok.values()):
        out.append("Sebagian sumber data tidak bisa dihubungi, jadi data ini mungkin belum lengkap.")
    log_event("attendance", role=role, days=len(dates), sources=ok)
    return _say(*out).rstrip()


def scrub(history: list[dict]) -> list[dict]:
    """Buang balasan presensi beserta pertanyaannya: nama dan jam anak tidak boleh ikut ke LLM."""
    out: list[dict] = []
    for m in history:
        if m["role"] == "assistant" and HEADER in m["content"]:
            if out and out[-1]["role"] == "user":
                out.pop()
            continue
        out.append(m)
    return out
