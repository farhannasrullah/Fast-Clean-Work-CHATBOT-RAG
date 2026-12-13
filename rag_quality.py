"""
rag_quality.py — Phase 3 untuk app.py (letakkan di folder yang sama dengan app.py)

Isi:
  - BM25 + hybrid_rank   : pencarian kata kunci (nama, angka, hari) digabung dengan vektor lewat RRF
  - Reranker             : cross-encoder opsional untuk mengurutkan ulang kandidat teratas
  - structured_chunks    : chunking sadar struktur (heading ikut jadi konteks, jadwal dijaga utuh per hari)
  - ocr_pages            : OCR halaman PDF hasil scan (dengan cache, supaya tidak OCR ulang tiap re-index)
  - postprocess_answer   : jawaban "tidak tahu" + eskalasi ke admin (tombol WhatsApp) + penjaga topik penting

Dependency TAMBAHAN (semuanya opsional; kalau tidak ada, fiturnya mati dengan pesan di layar):
  OCR      : pip install pypdfium2 pytesseract pillow
             + program Tesseract (Windows: installer UB Mannheim; Linux: apt install tesseract-ocr tesseract-ocr-ind)
  Reranker : memakai fastembed yang sudah terpasang (model diunduh sekali saat pertama jalan)

.env opsional:
  HYBRID=1                    # 0 = vektor saja (untuk membandingkan di eval)
  RERANK_MODEL=cross-encoder/mmarco-mMiniLMv2-L12-H384-v1   # kosongkan untuk mematikan reranker
  OCR=1  OCR_LANG=ind+eng  OCR_DPI=200  OCR_MAX_PAGES=40
  ADMIN_WHATSAPP=6281234567890   # nomor admin (format 62...); kosong = tombol WhatsApp tidak muncul
  STRICT_CRITICAL=1              # 1 = topik biaya/jadwal/tanggal tanpa rujukan -> dialihkan ke admin
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import date, timedelta
import os
import sys
import threading
from pathlib import Path
from typing import Callable
from urllib.parse import quote

import numpy as np

# Naikkan angka ini kalau logika chunking berubah -> index otomatis dibangun ulang
CHUNKER_VERSION = "5"   # v5: tabel Word/Excel/PowerPoint menjadi tabel Markdown


# ============================================================
# Normalisasi & tokenisasi (dipakai BM25 dan eval)
# ============================================================
def normalize_text(s: str) -> str:
    """Huruf kecil + samakan format angka: 500.000 -> 500000, 07.30 / 07:30 -> 0730, 'rp500' -> 'rp 500'."""
    s = s.lower()
    s = re.sub(r"(?<=\d)[.,](?=\d{3}\b)", "", s)   # pemisah ribuan
    s = re.sub(r"(?<=\d)[.:](?=\d{2}\b)", "", s)   # jam 07.30 / 07:30
    s = re.sub(r"(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])", " ", s)
    return s


STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "untuk", "apa", "apakah", "bagaimana", "berapa", "kapan", "dengan",
    "ini", "itu", "saya", "kak", "bina", "ada", "adalah", "atau", "pada", "dalam", "ya", "tolong", "mau",
    "bisa", "akan", "sudah", "boleh", "mohon", "tanya", "nya", "jam",
}


def tokenize(text: str) -> list[str]:
    out = []
    for t in re.findall(r"\w+", normalize_text(text)):
        if len(t) > 5 and t.endswith(("nya", "lah", "kah")):
            t = t[:-3]
        if t not in STOPWORDS:
            out.append(t)
    return out


# ============================================================
# BM25 (murni Python + NumPy, tanpa dependency baru)
# ============================================================
class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.n = len(docs)
        self.postings: dict[str, list[tuple[int, int]]] = {}
        lengths = []
        for i, d in enumerate(docs):
            toks = tokenize(d)
            lengths.append(len(toks))
            tf: dict[str, int] = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            for t, c in tf.items():
                self.postings.setdefault(t, []).append((i, c))
        self.dl = np.asarray(lengths, dtype=np.float32)
        self.avgdl = float(self.dl.mean()) if self.n else 0.0
        self.idf = {t: math.log(1 + (self.n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(self.n, dtype=np.float32)
        if not self.n or self.avgdl == 0:
            return s
        for t in set(tokenize(query)):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, tf in self.postings[t]:
                s[i] += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.dl[i] / self.avgdl))
        return s


def rrf(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal Rank Fusion: gabungkan beberapa urutan peringkat tanpa perlu menyamakan skala skor."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank)
    return fused


def hybrid_rank(dense: np.ndarray, bm25: np.ndarray | None, *, pool: int = 20, min_dense: float = 0.0) -> list[int]:
    """Indeks chunk, terbaik dulu. Vektor difilter min_dense; BM25 hanya memasukkan chunk yang benar-benar cocok kata."""
    rankings = [[int(i) for i in np.argsort(-dense)[:pool] if dense[i] >= min_dense]]
    if bm25 is not None and bm25.size and float(bm25.max()) > 0:
        rankings.append([int(i) for i in np.argsort(-bm25)[:pool] if bm25[i] > 0])
    fused = rrf(rankings)
    return sorted(fused, key=lambda i: (fused[i], float(dense[i])), reverse=True)


# ============================================================
# Reranker (cross-encoder)
# ============================================================
class Reranker:
    def __init__(self, model_name: str) -> None:
        from fastembed.common.model_description import ModelSource
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        if model_name not in {m["model"] for m in TextCrossEncoder.list_supported_models()}:  # mmarco: di luar daftar fastembed
            TextCrossEncoder.add_custom_model(model=model_name, sources=ModelSource(hf=model_name),
                                              model_file="onnx/model_quint8_avx2.onnx")
        print(f"[*] Memuat reranker: {model_name}")
        self.model = TextCrossEncoder(
            model_name,
            cache_dir=os.getenv("FASTEMBED_CACHE", ".fastembed_cache"),
            enable_cpu_mem_arena=False,
        )
        self._lock = threading.Lock()  # satu inferensi pada satu waktu

    def rerank(self, query: str, texts: list[str]) -> list[float]:
        with self._lock:
            return [float(s) for s in self.model.rerank(query, texts, batch_size=4)]

def load_reranker(model_name: str) -> Reranker | None:
    if model_name in ("", "off"):
        return None
    try:
        return Reranker(model_name)
    except Exception as e:  # tanpa reranker aplikasi tetap jalan
        print(f"[!] Reranker nonaktif ({model_name}): {e}", file=sys.stderr)
        return None


# ============================================================
# Chunking sadar struktur
# ============================================================
DAY_RE = re.compile(
    r"^\W*(?:hari\s+)?(senin|selasa|rabu|kamis|jum'?at|sabtu|"
    r"minggu(?!\s*(?:ke\b|pertama|kedua|ketiga|keempat|kelima|\d{1,2}\b(?![.:]\d))))\b", re.I)  # "Minggu 1" = pekan
HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.*\S)\s*$")
SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")


def _day(s: str) -> str | None:
    m = DAY_RE.match(s)
    return m.group(1).capitalize().replace("'", "") if m else None


def _is_caps_heading(line: str) -> bool:
    s = line.strip()
    letters = [c for c in s if c.isalpha()]
    return (3 <= len(s) <= 80 and len(letters) >= 3 and s.upper() == s and not s.endswith((".", ",", ";"))
            and not s.startswith("|") and len(letters) / len(s) >= 0.6 and " " in s)


def _prefix(heading: str, extra: str = "") -> str:
    head = f"[{heading}]\n" if heading else ""
    return head + (f"{extra}\n" if extra else "")


def _table_chunks(rows: list[str], heading: str, max_chars: int) -> list[str]:
    header, sep, body = [], [], rows
    if len(rows) >= 2 and SEP_RE.match(rows[1]):
        header, sep, body = [rows[0]], [rows[1]], rows[2:]
    elif rows:
        header, body = [rows[0]], rows[1:]
    head_txt = "\n".join(header + sep)

    def first_cell(r: str) -> str:
        cells = r.strip().strip("|").split("|")
        return cells[0].strip() if cells else ""

    days = [_day(first_cell(r)) for r in body]
    if sum(1 for d in days if d) >= 2:            # tabel jadwal: satu chunk per hari
        groups: list[tuple[str, list[str]]] = []
        for r, d in zip(body, days):
            if not groups or (d and d != groups[-1][0]):
                groups.append((d or "", [r]))
            else:
                groups[-1][1].append(r)           # baris lanjutan (kolom hari kosong)
        return [_prefix(heading, f"Hari {d}" if d else "") + "\n".join([head_txt] + rs).strip() for d, rs in groups]

    whole = _prefix(heading) + "\n".join(header + sep + body)
    if len(whole) <= max_chars:
        return [whole]
    out, cur = [], []
    for r in body:                                # tabel panjang: potong per kelompok baris, header diulang
        if cur and len(_prefix(heading) + head_txt + "\n" + "\n".join(cur + [r])) > max_chars:
            out.append(_prefix(heading) + "\n".join([head_txt] + cur))
            cur = []
        cur.append(r)
    if cur:
        out.append(_prefix(heading) + "\n".join([head_txt] + cur))
    return out


def structured_chunks(text: str, size: int, overlap: int,
                      prose_chunker: Callable[[str, int, int], list[str]],
                      max_table: int = 2200) -> list[str]:
    """Pecah dokumen per bagian (heading). Tabel dan jadwal harian dijaga utuh; sisanya memakai prose_chunker."""
    text = text.replace("\t", " ")
    lines = text.splitlines()

    # 1) bagi menjadi bagian-bagian berdasarkan heading
    sections: list[tuple[str, list[str]]] = []
    path: list[tuple[int, str]] = []
    cur_head, cur_lines = "", []
    for ln in lines:
        m = HEADING_RE.match(ln)
        if m:
            level, title = len(m.group(1)), m.group(2).strip()
            sections.append((cur_head, cur_lines))
            path = [p for p in path if p[0] < level] + [(level, title)]
            cur_head, cur_lines = " > ".join(t for _, t in path), []
        elif _is_caps_heading(ln):
            sections.append((cur_head, cur_lines))
            cur_head, cur_lines = ln.strip(), []
            path = [(1, cur_head)]
        else:
            cur_lines.append(ln)
    sections.append((cur_head, cur_lines))

    out: list[str] = []
    for heading, sec in sections:
        # 2) pisahkan tabel Markdown dari teks biasa
        segs: list[tuple[str, list[str]]] = []
        for ln in sec:
            kind = "table" if ln.strip().startswith("|") else "text"
            if segs and segs[-1][0] == kind:
                segs[-1][1].append(ln)
            else:
                segs.append((kind, [ln]))

        for n, (kind, seg) in enumerate(segs):
            if kind == "table":
                before = [ln.strip() for ln in segs[n - 1][1] if ln.strip()] if n else []
                caption = before[-1] if before and len(before[-1]) <= 120 else ""  # kalimat tepat di atas tabel
                label = " > ".join(p for p in (heading, caption) if p)
                out.extend(_table_chunks([r for r in seg if r.strip()], label, max_table))
                continue

            # 3) teks biasa: kalau ada >= 2 hari berbeda di awal baris, anggap jadwal harian
            day_idx = [i for i, ln in enumerate(seg) if _day(ln)]
            if len({_day(seg[i]) for i in day_idx}) >= 2:
                intro = "\n".join(seg[:day_idx[0]]).strip()
                if intro:
                    out.extend(_prefix(heading) + p for p in prose_chunker(intro, size, overlap))
                starts, prev = [], None               # baris 'Senin ...' berturut-turut = satu blok hari
                for i in day_idx:
                    if _day(seg[i]) != prev:
                        starts.append(i)
                        prev = _day(seg[i])
                bounds = starts + [len(seg)]
                for a, b in zip(bounds, bounds[1:]):
                    block = "\n".join(seg[a:b]).strip()
                    day = _day(seg[a])
                    if len(block) > size * 2.5:   # satu hari terlalu panjang: tetap diberi label hari
                        out.extend(_prefix(heading, f"Hari {day}") + p for p in prose_chunker(block, size, overlap))
                    else:
                        out.append(_prefix(heading, f"Hari {day}") + block)
            else:
                body = "\n".join(seg).strip()
                only_caption = n + 1 < len(segs) and len(body) <= 120 and "\n" not in body  # sudah di chunk tabel
                if body and not only_caption:
                    out.extend(_prefix(heading) + p for p in prose_chunker(body, size, overlap))
    return [c for c in out if c.strip()]


# ============================================================
# OCR untuk PDF hasil scan
# ============================================================
_ocr_warned = False


def _ocr_libs():
    """Return (pdfium, pytesseract) atau None bila belum terpasang (peringatan hanya sekali)."""
    global _ocr_warned
    try:
        import pypdfium2 as pdfium
        import pytesseract
        pytesseract.get_tesseract_version()
        return pdfium, pytesseract
    except Exception as e:
        if not _ocr_warned:
            _ocr_warned = True
            print(f"[!] OCR nonaktif ({type(e).__name__}: {e}). Perlu: pip install pypdfium2 pytesseract pillow "
                  f"+ program Tesseract (paket bahasa 'ind').", file=sys.stderr)
        return None


def ocr_pages(path: Path, pages: list[int], cache_dir: Path, lang: str = "ind+eng",
              dpi: int = 200, max_pages: int = 40, skipped: list[int] | None = None) -> dict[int, str]:
    """OCR halaman (nomor 1-based) dari PDF. Hasil di-cache per isi file, jadi re-index tidak mengulang OCR.
    skipped: diisi nomor halaman yang tidak dibaca karena melewati max_pages."""
    if not pages:
        return {}
    libs = _ocr_libs()
    if libs is None:
        return {}
    pdfium, pytesseract = libs

    try:
        have = set(pytesseract.get_languages(config=""))
        wanted = [x for x in lang.split("+") if x in have]
        if len(wanted) < len(lang.split("+")):
            print(f"[!] Bahasa OCR tidak lengkap (tersedia: {sorted(have)}); memakai: {wanted or ['eng']}", file=sys.stderr)
        lang = "+".join(wanted) or "eng"
    except Exception:
        pass

    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    cache_file = cache_dir / f"{digest}-{lang.replace('+', '_')}-{dpi}.json"
    cache: dict[str, str] = {}
    if cache_file.exists():
        try:
            cache = json.loads(cache_file.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    pending = [p for p in pages if str(p) not in cache]
    todo = pending[:max_pages]
    if skipped is not None:
        skipped.extend(pending[max_pages:])
    if todo:
        print(f"[*] OCR {path.name}: {len(todo)} halaman (bisa beberapa detik per halaman)...")
        pdf = pdfium.PdfDocument(str(path))
        try:
            for p in todo:
                img = pdf[p - 1].render(scale=dpi / 72).to_pil()
                cache[str(p)] = pytesseract.image_to_string(img, lang=lang, config="--psm 6").strip()
        finally:
            pdf.close()
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        except OSError as e:
            print(f"[!] Cache OCR tidak bisa ditulis: {e}", file=sys.stderr)
    return {p: cache[str(p)] for p in pages if cache.get(str(p))}


# ============================================================
# Jawaban "tidak tahu" + eskalasi ke admin
# ============================================================
UNKNOWN_MARK = "[[TIDAK_TAHU]]"
_MARK_RE = re.compile(r"\[\[\s*TIDAK_TAHU\s*\]\]", re.I)

# Topik yang salahnya merugikan orang tua: biaya, jadwal, tanggal, syarat pendaftaran
# Kata dibatasi \b di kedua sisi + pengecualian frasa parenting yang umum ("harga diri", "jadwal tidur anak",
# "daftar lagu"), supaya pertanyaan umum (aturan B) tidak ikut dipaksa ke admin.
CRITICAL_RE = re.compile(
    r"\b(?:biaya\w*|spp|uang\s+(?:pangkal|gedung|seragam|kegiatan|buku|sekolah)|(?:mem|di)?bayar\w*|pembayaran|"
    r"tarif|harga(?!\s+diri)|rp\.?\s?\d[\d.,]*|"
    r"jadwal\w*(?!\s+(?:tidur|makan|harian\s+anak|anak\s+di\s+rumah))|jam\s+(?:masuk|pulang|belajar|istirahat|sekolah)|(?:jam|pukul)\s+berapa|"
    r"tanggal(?!\s+lahir)\w*|pendaftaran|(?:men)?daftar(?:kan|\s+ulang|\s+(?:di|ke)\s+(?:sini|sekolah|tk))|"
    r"ppdb|spmb|libur\w*|kalender|syarat\w*|diskon|potongan\s+biaya|beasiswa|(?:di)?cicil\w*|(?:di)?angsur\w*)\b",
    re.I,
)

SAFE_UNKNOWN = ("Mohon maaf, saya belum menemukan informasi yang pasti tentang hal ini di dokumen sekolah, "
                "jadi saya tidak mau menebak. Untuk kepastiannya, silakan tanyakan langsung ke admin sekolah ya.")


def is_critical(question: str) -> bool:
    return bool(CRITICAL_RE.search(question))


def _numbers(s: str) -> set[str]:
    """Angka >= 3 digit ('1,5 juta' dan '500 ribu' dijabarkan) dan jam ('7.30', '07:30:00' -> '7:30')."""
    s = re.sub(r"\[\d{1,2}\]", " ", s)
    s = re.sub(r"(?<=\d)[.,](?=\d{3}\b)", "", s)
    s = re.sub(r"(\d+(?:[.,]\d+)?)\s*(juta|jt|ribu|rb)\b",
               lambda m: str(round(float(m[1].replace(",", ".")) * (1_000_000 if m[2][0] in "jJ" else 1_000))), s, flags=re.I)
    times = re.findall(r"(?<![\d.,:/])([01]?\d|2[0-4])[.:]([0-5]\d)(?::\d{2})?(?![.,:]?\d)", s)
    return set(re.findall(r"\d{3,}", s)) | {f"{int(h)}:{m}" for h, m in times}


_MONTHS = ("jan(?:uari)?", "(?:feb|peb)(?:ruari)?", "mar(?:et)?", "apr(?:il)?", "mei", "juni?", "juli?",
           "(?:agu(?:stus)?|agt|ags)", "sep(?:t|tember)?", "okt(?:ober)?", "no[vp](?:ember)?", "des(?:ember)?")
_MONTH = "|".join(_MONTHS)
# "14 Juli", "14 - 18 Juli", "14 dan 18 Juli": semua angka sebelum nama bulan adalah tanggal
_DATE_RE = re.compile(rf"\b((?:\d{{1,2}}\s*(?:-|–|—|,|&|/|dan|s\.?d\.?|s/d|sampai|hingga)\s*)*\d{{1,2}})\s*({_MONTH})\b", re.I)
_NUM_DATE_RE = re.compile(r"\b(?:\d{4}-(\d\d)-(\d\d)|(\d{1,2})[/.-](\d{1,2})[/.-]\d{4})\b")  # 2026-07-14, 14.07.2026
_RANGE_RE = re.compile(rf"\b(\d{{1,2}})\s*({_MONTH})?(?:\s+\d{{4}})?\s*(?:-|–|—|s\.?d\.?|s/d|sampai(?:\s+dengan)?|hingga)\s*"
                       rf"(?:tanggal\s+)?(\d{{1,2}})\s*({_MONTH})\b", re.I)
_WEEK_Q = re.compile(r"\b(?:minggu|pekan|senin|selasa|rabu|kamis|jum'?at|sabtu)\b", re.I)


def _month_no(name: str) -> int:
    return next(i for i, pat in enumerate(_MONTHS, 1) if re.fullmatch(pat, name, re.I))


def _dates(s: str) -> set[tuple[int, int]]:
    """{(hari, bulan)} yang tertulis di teks."""
    found = {(int(d), _month_no(m[2])) for m in _DATE_RE.finditer(s) for d in re.findall(r"\d+", m[1])}
    found |= {(int(m[2] or m[3]), int(m[1] or m[4])) for m in _NUM_DATE_RE.finditer(s)}
    return found


def _range_dates(s: str) -> set[tuple[int, int]]:
    """Semua hari di dalam rentang: "14 - 18 Juli", "30 Juli s.d. 2 Agustus", "22 Desember - 3 Januari"."""
    out: set[tuple[int, int]] = set()
    for first, month1, last, month2 in _RANGE_RE.findall(s):
        try:
            end = date(2000, _month_no(month2), int(last))
            start = date(2000, _month_no(month1 or month2), int(first))
            if start > end:  # melewati pergantian tahun
                start = start.replace(year=1999)
        except ValueError:
            continue
        if (end - start).days <= 100:
            out |= {(d.day, d.month) for d in (start + timedelta(days=i) for i in range((end - start).days + 1))}
    return out


def _near_dates(question: str, time_ctx: str) -> set[tuple[int, int]]:
    """Minggu ini dan depan, bila pertanyaannya soal minggu/hari: bot menghitung tanggalnya dari kalender."""
    first, year = _DATE_RE.search(time_ctx), re.search(r"\b20\d\d\b", time_ctx)
    if not (first and year and _WEEK_Q.search(question)):
        return set()
    today = date(int(year[0]), _month_no(first[2]), int(re.findall(r"\d+", first[1])[-1]))
    monday = today - timedelta(days=today.weekday())
    return {(d.day, d.month) for d in (monday + timedelta(days=i) for i in range(14))}


def _unsupported_dates(answer: str, context: str, allowed: str, asked: str = "") -> set[str]:
    have = _dates(context) | _range_dates(context)
    known = have | _dates(allowed) | _dates(asked) | _near_dates(asked, allowed)  # tanggal yang disebut penanya boleh diulang
    out = set()
    for day, month in _dates(answer) - known:
        # kalender berbentuk tabel: bulan di judul, tanggalnya angka saja. Hanya dipercaya bila
        # dokumen tidak menulis tanggal lain untuk bulan itu.
        under_heading = (re.search(rf"\b(?:{_MONTHS[month - 1]})\b", context, re.I)
                         and (re.search(rf"(?m)(?:^|\|)[ \t]*0?{day}[ \t]*(?:\||$)", context)  # sel tabel
                              or (all(m != month for _, m in have)
                                  and re.search(rf"(?<![\d.,:])0?{day}(?![\d.,:])", context))))
        if not under_heading:
            out.add(f"{day}/{month}")
    return out


def unsupported_numbers(answer: str, context: str, allowed: str = "", asked: str = "") -> set[str]:
    """Angka (nominal rupiah, jam) dan tanggal di jawaban yang tidak ada di konteks maupun di info waktu."""
    return (_numbers(answer) - _numbers(context) - _numbers(allowed)
            | _unsupported_dates(answer, context, allowed, asked))


def build_wa_url(number: str, question: str) -> str:
    digits = re.sub(r"\D", "", number or "")
    if not digits:
        return ""
    if digits.startswith("0"):
        digits = "62" + digits[1:]
    text = f"Halo admin, saya bertanya lewat Kak Bina: {question.strip()[:300]}"
    return f"https://wa.me/{digits}?text={quote(text)}"


# gpt-oss sering merujuk dengan 【1】, 【1†L1-L3】, atau [[1]]; seragamkan jadi [1] agar dikenali sebagai rujukan
_CITE_RE = re.compile(r"(?:【|\[\[)\s*(\d{1,2}(?:\s*,\s*\d{1,2})*)(?:†[^】\]]*)?\s*(?:】|\]\])")


def postprocess_answer(question: str, raw: str, context_text: str, time_ctx: str,
                       wa_number: str = "", strict: bool = True, critical: bool | None = None) -> dict:
    """Bersihkan penanda, lalu putuskan apakah jawaban perlu dialihkan ke admin.
    critical: hasil deteksi dari pemanggil (pertanyaan asli ATAU versi rewrite). None = deteksi dari `question`.
    Return {answer, escalate, wa_url, reason}. reason: None | 'tidak_ada_di_dokumen' | 'topik_penting_tanpa_rujukan'
    | 'angka_tidak_ada_di_konteks'."""
    if critical is None:
        critical = is_critical(question)
    marked = bool(_MARK_RE.search(raw))
    answer = _CITE_RE.sub(lambda m: "".join(f"[{n.strip()}]" for n in m[1].split(",")),
                          _MARK_RE.sub("", raw)).strip()
    reason = None

    if marked:
        reason = "tidak_ada_di_dokumen"
        if not answer:
            answer = SAFE_UNKNOWN
        elif "admin" not in answer.lower():
            answer += "\n\nUntuk kepastiannya, silakan hubungi admin sekolah ya."
    elif strict and critical:
        if not re.search(r"\[\d{1,2}\]", answer):
            reason = "topik_penting_tanpa_rujukan"
        elif unsupported_numbers(answer, context_text, time_ctx, question):
            reason = "angka_tidak_ada_di_konteks"
        if reason:
            answer = SAFE_UNKNOWN

    escalate = reason is not None
    return {"answer": answer, "escalate": escalate, "reason": reason,
            "wa_url": build_wa_url(wa_number, question) if escalate else ""}