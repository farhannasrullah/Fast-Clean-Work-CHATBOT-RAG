"""Uji ablasi Kak Bina dengan pipeline asli app.py (Config, VectorStore, RAGChatbot), bukan tiruan.

Konfigurasi retrieval (faktorial 2x2 dari saklar Config.hybrid dan Config.rerank_model):
  dense          vektor saja
  hybrid         vektor + BM25 (RRF)            = Railway Free (RAM 0,5 GB, reranker mati)
  dense_rerank   vektor + cross-encoder
  hybrid_rerank  vektor + BM25 + cross-encoder  = lingkungan uji lokal

  python eval/ablasi.py retrieval              tanpa Groq: peringkat chunk dan waktu pencarian, 4 konfigurasi
  python eval/ablasi.py e2e --batas 40         dengan Groq: jawaban lengkap per konfigurasi (bisa dicicil per hari)
  python eval/analisis.py                      metrik dan uji statistik

Dokumen diambil dari Firestore (restore_docs, hanya baca). Hasil ditulis ke eval/hasil/ (tidak di-commit).
"""
import argparse
import json
import os
import platform
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
os.chdir(ROOT)  # Config memakai path relatif: docs/, .rag_index/, logs/
sys.path.insert(0, str(ROOT))

import app  # noqa: E402  (memuat .env)
import llm_router  # noqa: E402
from rag_quality import load_reranker  # noqa: E402

KONFIG = {"dense": (False, False), "hybrid": (True, False), "dense_rerank": (False, True), "hybrid_rerank": (True, True)}
RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"  # bawaan Config.rerank_model
OUT = HERE / "hasil"
LLM_RUTE = {"rag", "fakta_terkini"}


def seeds() -> list[dict]:
    return [json.loads(x) for x in (HERE / "seed_pertanyaan.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]


def pasang(cfg, store, reranker, nama: str) -> None:
    """Ganti konfigurasi tanpa memuat ulang indeks: search() membaca kedua saklar ini tiap panggilan."""
    cfg.hybrid, pakai_rerank = KONFIG[nama]
    store.reranker = reranker if pakai_rerank else None


def muat_dokumen(cfg) -> None:
    masalah = app.restore_docs(cfg)
    if masalah:
        sys.exit(f"[!] {masalah}")
    if not app.doc_files(cfg):
        sys.exit("[!] Tidak ada dokumen: isi kredensial Firestore di .env atau taruh dokumen di docs/.")


def tulis(path: Path, rows: list[dict], mode: str = "a") -> None:
    with path.open(mode, encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def retrieval(a) -> None:
    cfg = app.Config(rerank_model="off", cache_ttl=0)
    muat_dokumen(cfg)
    store = app.VectorStore(cfg, app.Embedder(cfg.embed_model))
    store.load_or_build()
    reranker = load_reranker(RERANK_MODEL)
    if reranker is None:
        sys.exit("[!] Reranker gagal dimuat; konfigurasi *_rerank tidak bisa diuji.")
    chunks = store.chunks
    pos = {id(c): i for i, c in enumerate(chunks)}
    tulis(OUT / "korpus.jsonl", [{"i": i, "source": c.source, "page": c.page, "text": c.text}
                                 for i, c in enumerate(chunks)], "w")
    budget = SimpleNamespace(cfg=cfg)  # RAGChatbot._budget hanya membaca self.cfg

    rows, todo = [], [s for s in seeds() if s["rute"] == "rag"]
    for nama in KONFIG:  # pemanasan tiap konfigurasi agar pemuatan model tidak terhitung
        pasang(cfg, store, reranker, nama)
        store.search("jadwal kegiatan", 2, 0.0)
    for n, s in enumerate(todo, 1):
        q = app.expand_relative_days(s.get("pertanyaan_mandiri") or s["pertanyaan"])
        kritis = app.is_critical(q)
        k_ctx = cfg.top_k if kritis else min(cfg.top_k, cfg.non_critical_k)
        for nama in KONFIG:
            pasang(cfg, store, reranker, nama)
            store.embedder._qcache.clear()  # tiap konfigurasi membayar embedding kueri sendiri
            t0 = time.perf_counter()
            res = store.search(q, cfg.top_k, cfg.min_score)
            ms = (time.perf_counter() - t0) * 1000
            konteks = app.RAGChatbot._budget(budget, res[:k_ctx], kritis)
            rows.append({"id": s["id"], "konfigurasi": nama, "kueri": q, "kritis": kritis, "ms": round(ms, 1),
                         "peringkat": [pos[id(c)] for c, _ in res], "skor": [round(x, 4) for _, x in res],
                         "konteks": [pos[id(c)] for c, _ in konteks]})
        print(f"[{n}/{len(todo)}] {s['id']}")
    tulis(OUT / "retrieval.jsonl", rows, "w")
    meta = {"waktu": datetime.now().isoformat(timespec="seconds"), "chunk": len(chunks),
            "dokumen": sorted({c.source for c in chunks}), "cpu": platform.processor() or platform.machine(),
            "top_k": cfg.top_k, "non_critical_k": cfg.non_critical_k, "min_score": cfg.min_score,
            "rerank_pool": cfg.rerank_pool, "candidate_pool": cfg.candidate_pool, "embed_model": cfg.embed_model,
            "rerank_model": RERANK_MODEL}
    (OUT / "retrieval_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Selesai: {len(rows)} baris -> {OUT / 'retrieval.jsonl'}")


EVENTS: list[dict] = []


def sadap(fn):
    """Salin log_event milik app/llm_router (rid, model, waktu tiap tahap, token, alasan eskalasi, putusan guard)."""
    def wrapped(event, level="info", **fields):
        EVENTS.append({"event": event, **fields})
        fn(event, level, **fields)
    return wrapped


def e2e(a) -> None:
    konf = a.konfigurasi.split(",")
    assert set(konf) <= set(KONFIG), f"konfigurasi tidak dikenal: {konf}"
    over = {"rerank_model": RERANK_MODEL, "cache_ttl": 0}  # cache mati: tiap pertanyaan benar-benar diproses
    if a.model:
        over["llm_model"] = a.model
    if not a.cadangan:
        over["fallback_models"] = []  # kuota habis = berhenti, bukan diam-diam pindah model
    cfg = app.Config(**over)
    app.log_event, llm_router.log_event = sadap(app.log_event), sadap(llm_router.log_event)
    muat_dokumen(cfg)
    bot = app.RAGChatbot(cfg)
    bot.index()
    reranker = bot.store.reranker
    if reranker is None and any(KONFIG[k][1] for k in konf):
        sys.exit("[!] Reranker gagal dimuat.")

    label = {k: f"{k}@{a.model.split('/')[-1]}" if a.model else k for k in konf}  # generator lain = konfigurasi lain
    out, ev_path = OUT / "e2e.jsonl", OUT / "peristiwa.jsonl"
    done = set()
    if out.exists():
        done = {(r["id"], r["konfigurasi"]) for r in map(json.loads, out.read_text(encoding="utf-8").splitlines())
                if not r.get("galat")}
    todo = [s for s in seeds() if s["rute"] != "presensi"  # presensi butuh SSO dan data wajah, di luar uji RAG
            and any((s["id"], label[k]) not in done for k in konf)]
    llm_left = sum(s["rute"] in LLM_RUTE for s in todo)
    print(f"{len(done)} selesai; {len(todo)} pertanyaan tersisa ({llm_left} memakai LLM) x {len(konf)} konfigurasi")

    n_llm = 0
    for s in todo:
        if a.batas and n_llm >= a.batas:
            print(f"Batas {a.batas} pertanyaan LLM tercapai. Jalankan lagi besok untuk melanjutkan.")
            break
        for nama in konf:
            if (s["id"], label[nama]) in done:
                continue
            pasang(cfg, bot.store, reranker, nama)
            row = {"id": s["id"], "konfigurasi": label[nama], "model_generator": cfg.llm_model,
                   "waktu": datetime.now().isoformat(timespec="seconds")}
            habis = False
            for attempt in range(2):
                row["rid"] = f"{s['id']}-{nama}-{uuid.uuid4().hex[:6]}"
                t0, first, final = time.perf_counter(), None, None
                try:
                    for ev in bot.answer_stream(s["pertanyaan"], s.get("riwayat", []), rid=row["rid"]):
                        if ev["type"] in ("delta", "final") and first is None:
                            first = time.perf_counter() - t0
                        if ev["type"] == "final":
                            final = ev
                    row.update(jawaban=final.get("answer", ""), escalate=bool(final.get("escalate")),
                               sumber=final.get("sources") or [], ttft_s=round(first, 3),
                               total_s=round(time.perf_counter() - t0, 3), galat="")
                    habis = False
                    break
                except Exception as e:  # 429 = TPM penuh: tunggu satu menit lalu ulang sekali
                    row["galat"] = f"{type(e).__name__}: {str(e)[:200]}"
                    habis = app.friendly_error(e)[0] == 429
                    if not habis or attempt:
                        break
                    time.sleep(65)
            time.sleep(2 if s["rute"] in LLM_RUTE else 0)  # beri waktu putusan prompt guard (mode log) tercatat
            tulis(out, [row])
            batch = EVENTS[:]
            del EVENTS[:len(batch)]  # thread penjaga bisa menambah peristiwa saat ini
            tulis(ev_path, batch)
            print(f"{s['id']} [{label[nama]}] {row.get('total_s', '-')}s {row['galat'] or 'ok'}")
            if habis:
                sys.exit("Kuota Groq habis. Jalankan perintah yang sama besok; yang sudah selesai dilewati.")
        if s["rute"] in LLM_RUTE:
            n_llm += 1
            time.sleep(a.jeda)
    time.sleep(3)
    tulis(ev_path, list(EVENTS))


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode", required=True)
    sub.add_parser("retrieval")
    e = sub.add_parser("e2e")
    e.add_argument("--konfigurasi", default="hybrid,hybrid_rerank")
    e.add_argument("--model", default="", help="generator; kosong = GROQ_MODEL di .env")
    e.add_argument("--cadangan", action="store_true", help="izinkan model cadangan saat kuota habis")
    e.add_argument("--batas", type=int, default=20, help="maks. pertanyaan ber-LLM per jalan (x jumlah konfigurasi)")
    e.add_argument("--jeda", type=float, default=60, help="detik antar pertanyaan ber-LLM (TPM 8.000)")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    retrieval(a) if a.mode == "retrieval" else e2e(a)


if __name__ == "__main__":
    main()
