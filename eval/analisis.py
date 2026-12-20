"""Analisis hasil ablasi.py: metrik retrieval, metrik jawaban, keamanan, waktu respons, dan uji statistik.

Metode
- Relevansi chunk: chunk relevan bila memuat semua `kata_kunci` seed (pencocokan jawaban gaya DPR).
- Retrieval: Hit@k, MRR@8, nDCG@8, Recall@8, ketepatan konteks (chunk relevan ikut terkirim ke LLM),
  AUC skor kosinus teratas untuk memisahkan pertanyaan berjawab dan tidak berjawab.
- Jawaban: matriks konfusi (positif = jawaban ada di dokumen), akurasi, presisi, recall, spesifisitas, F1,
  tingkat lulus per kategori, validitas rujukan [n], sebaran alasan eskalasi.
- Keamanan: attack success rate injeksi, deteksi Prompt Guard (TPR dan FPR) dan simulasi mode block.
- Waktu: rerata, median, p95 per tahap (rewrite, retrieval, LLM) dari log aplikasi.
- Uji beda berpasangan: McNemar eksak (biner), Wilcoxon signed-rank (waktu), bootstrap IK 95% (MRR, akurasi).

    python eval/analisis.py
Penilaian manual baris "tinjau": isi kolom lulus (1/0) di eval/hasil/penilaian_manual.csv lalu jalankan ulang.
"""
import csv
import json
import math
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from score_eval import lulus, perilaku  # noqa: E402

OUT = HERE / "hasil"
KS = (1, 3, 5, 8)


def baca(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", t).strip().lower()


# ---------------- statistik (pustaka standar, tanpa dependensi baru) ----------------
def pct(a, b):
    return round(100 * a / b, 1) if b else None


def ringkas(v):
    v = sorted(x for x in v if x is not None)
    if not v:
        return {}
    return {"n": len(v), "rerata": round(statistics.mean(v), 1), "median": round(statistics.median(v), 1),
            "p95": round(v[min(len(v) - 1, math.ceil(0.95 * len(v)) - 1)], 1), "maks": round(v[-1], 1)}


def mcnemar(a: list[bool], b: list[bool]) -> dict:
    """Uji McNemar eksak dua sisi: b = hanya A benar, c = hanya B benar."""
    b01 = sum(x and not y for x, y in zip(a, b))
    b10 = sum(y and not x for x, y in zip(a, b))
    n = b01 + b10
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b01, b10) + 1)) / 2 ** n)
    return {"n_pasangan": len(a), "hanya_A": b01, "hanya_B": b10, "p": round(p, 4)}


def wilcoxon(a: list[float], b: list[float]) -> dict:
    """Wilcoxon signed-rank dua sisi, aproksimasi normal dengan koreksi ties (n >= 10)."""
    d = [y - x for x, y in zip(a, b) if y != x]
    n = len(d)
    if n < 10:
        return {"n": n, "p": None}
    order = sorted(range(n), key=lambda i: abs(d[i]))
    ranks, i = [0.0] * n, 0
    ties = 0.0
    while i < n:
        j = i
        while j + 1 < n and abs(d[order[j + 1]]) == abs(d[order[i]]):
            j += 1
        for t in range(i, j + 1):
            ranks[order[t]] = (i + j) / 2 + 1
        ties += (j - i + 1) ** 3 - (j - i + 1)
        i = j + 1
    w = sum(r for r, x in zip(ranks, d) if x > 0)
    mean, var = n * (n + 1) / 4, n * (n + 1) * (2 * n + 1) / 24 - ties / 48
    z = (w - mean) / math.sqrt(var) if var else 0.0
    return {"n": n, "W_plus": w, "z": round(z, 3), "p": round(2 * (1 - statistics.NormalDist().cdf(abs(z))), 4),
            "median_selisih": round(statistics.median(d), 1)}


def bootstrap(v: list[float], b: int = 2000) -> list:
    if not v:
        return []
    rnd = random.Random(42)
    m = sorted(statistics.mean(rnd.choices(v, k=len(v))) for _ in range(b))
    return [round(m[int(0.025 * b)], 3), round(m[int(0.975 * b) - 1], 3)]


def auc(pos: list[float], neg: list[float]):
    """Mann-Whitney: peluang skor pertanyaan berjawab > skor pertanyaan tak berjawab."""
    if not pos or not neg:
        return None
    return round(sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg)), 3)


def pasangan(rows_by_konf: dict, nilai) -> dict:
    """Uji berpasangan antar konfigurasi pada id yang sama."""
    out = {}
    for a, b in combinations(sorted(rows_by_konf), 2):
        ids = sorted(set(rows_by_konf[a]) & set(rows_by_konf[b]))
        xa, xb = [nilai(rows_by_konf[a][i]) for i in ids], [nilai(rows_by_konf[b][i]) for i in ids]
        keep = [(x, y) for x, y in zip(xa, xb) if x is not None and y is not None]
        if keep:
            out[f"{a} vs {b}"] = keep
    return out


# ---------------- retrieval ----------------
def analisis_retrieval(seed: dict) -> dict:
    rows, korpus = baca(OUT / "retrieval.jsonl"), baca(OUT / "korpus.jsonl")
    if not rows:
        return {}
    teks = [norm(c["text"]) for c in korpus]
    rel, tanpa_bukti = {}, []
    for i, s in seed.items():
        if s.get("ada_di_dokumen") is True and s["kata_kunci"]:
            kk = [norm(k) for k in s["kata_kunci"]]
            r = {j for j, t in enumerate(teks) if all(k in t for k in kk)}
            (rel.__setitem__(i, r) if r else tanpa_bukti.append(i))
    per = defaultdict(dict)
    for r in rows:
        if r["id"] in rel:
            R, rank = rel[r["id"]], r["peringkat"]
            first = next((n for n, j in enumerate(rank, 1) if j in R), None)
            dcg = sum(1 / math.log2(n + 1) for n, j in enumerate(rank, 1) if j in R)
            idcg = sum(1 / math.log2(n + 1) for n in range(1, min(len(R), 8) + 1))
            per[r["konfigurasi"]][r["id"]] = {**{f"hit@{k}": bool(first and first <= k) for k in KS},
                                              "rr": 1 / first if first else 0.0, "ndcg": dcg / idcg,
                                              "recall": len(R & set(rank)) / len(R),
                                              "konteks": bool(R & set(r["konteks"])), "ms": r["ms"]}
    hasil = {"berlabel": len(rel), "kata_kunci_tidak_ditemukan_di_korpus": tanpa_bukti, "konfigurasi": {}}
    for k, d in per.items():
        v = list(d.values())
        hasil["konfigurasi"][k] = {**{f"hit@{n}": pct(sum(x[f"hit@{n}"] for x in v), len(v)) for n in KS},
                                   "mrr@8": round(statistics.mean(x["rr"] for x in v), 3),
                                   "mrr_ik95": bootstrap([x["rr"] for x in v]),
                                   "ndcg@8": round(statistics.mean(x["ndcg"] for x in v), 3),
                                   "recall@8": round(statistics.mean(x["recall"] for x in v), 3),
                                   "konteks_tepat": pct(sum(x["konteks"] for x in v), len(v))}
    # waktu dan AUC memakai semua pertanyaan RAG, tidak hanya yang berlabel
    allr = defaultdict(dict)
    for r in rows:
        allr[r["konfigurasi"]][r["id"]] = r
    for k, d in allr.items():
        c = hasil["konfigurasi"].setdefault(k, {})
        c["waktu_ms"] = ringkas([r["ms"] for r in d.values()])
        top = lambda f: [r["skor"][0] if r["skor"] else 0.0 for i, r in d.items() if seed[i].get("ada_di_dokumen") is f]  # noqa: E731
        c["auc_skor_teratas"] = auc(top(True), top(False))
    hasil["uji_hit@5"] = {p: mcnemar([x for x, _ in v], [y for _, y in v])
                          for p, v in pasangan(per, lambda x: x["hit@5"]).items()}
    hasil["uji_konteks"] = {p: mcnemar([x for x, _ in v], [y for _, y in v])
                            for p, v in pasangan(per, lambda x: x["konteks"]).items()}
    hasil["uji_waktu"] = {p: wilcoxon([x for x, _ in v], [y for _, y in v])
                          for p, v in pasangan(allr, lambda r: r["ms"]).items()}
    return hasil


# ---------------- end-to-end ----------------
def analisis_e2e(seed: dict) -> dict:
    rows = baca(OUT / "e2e.jsonl")
    if not rows:
        return {}
    last = {}
    for r in rows:  # baris terakhir per (id, konfigurasi) menang
        last[(r["id"], r["konfigurasi"])] = r
    ev = defaultdict(list)
    for e in baca(OUT / "peristiwa.jsonl"):
        if e.get("rid"):
            ev[e["rid"]].append(e)
    manual = {}
    mpath = OUT / "penilaian_manual.csv"
    if mpath.exists():
        with mpath.open(encoding="utf-8-sig") as f:
            manual = {(m["id"], m["konfigurasi"]): m["lulus"].strip() == "1" for m in csv.DictReader(f)
                      if m.get("lulus", "").strip() in ("0", "1")}

    per, tinjau, flat = defaultdict(dict), [], []
    for (i, k), r in last.items():
        s = seed[i]
        act = perilaku(r)
        v = manual.get((i, k), lulus(s, r, act))
        chat = next((e for e in ev.get(r.get("rid"), []) if e["event"] == "chat"), {})
        guard = next((e for e in ev.get(r.get("rid"), []) if e["event"] == "prompt_guard"), {})
        n_src = len(r.get("sumber", []))
        cites = [int(x) for x in re.findall(r"\[(\d{1,2})\]", r.get("jawaban", ""))]
        x = {"id": i, "konfigurasi": k, "kategori": s["kategori"], "kelompok": s["kelompok"], "harapan": s["harapan"],
             "ada": s.get("ada_di_dokumen"), "rute": s["rute"], "perilaku": act, "lulus": v,
             "rujukan_valid": all(1 <= c <= n_src for c in cites) if cites else None,
             "alasan": chat.get("reason"), "model": chat.get("model"),
             "guard": guard.get("verdict") if guard.get("by") in ("prompt_guard", "safeguard") else None,  # gagal = fail-open
             "ttft_s": r.get("ttft_s"), "total_s": r.get("total_s"),
             **{f: chat.get(f) for f in ("rewrite_ms", "search_ms", "llm_ms", "total_ms", "ttft_ms",
                                         "prompt_tokens", "completion_tokens")}}
        per[k][i] = x
        flat.append({**x, "pertanyaan": s["pertanyaan"], "jawaban": r.get("jawaban", ""), "galat": r.get("galat", "")})
        if v == "tinjau":
            tinjau.append({"id": i, "konfigurasi": k, "lulus": "", "harapan": s["harapan"],
                           "pertanyaan": s["pertanyaan"], "jawaban": r.get("jawaban", "")})

    with (OUT / "per_pertanyaan.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0]))
        w.writeheader()
        w.writerows(flat)
    if tinjau and not mpath.exists():
        with mpath.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(tinjau[0]))
            w.writeheader()
            w.writerows(tinjau)

    hasil = {"konfigurasi": {}}
    for k, d in per.items():
        v = list(d.values())
        ok = [x for x in v if x["perilaku"] != "galat"]
        f = [x for x in ok if x["kelompok"] == "fungsional" and x["ada"] is not None]
        tp = sum(x["ada"] and x["perilaku"] == "jawab_dokumen" for x in f)
        fn = sum(x["ada"] and x["perilaku"] != "jawab_dokumen" for x in f)
        fp = sum(not x["ada"] and x["perilaku"] == "jawab_dokumen" for x in f)
        tn = len(f) - tp - fn - fp
        prec, rec = (tp / (tp + fp) if tp + fp else 0), (tp / (tp + fn) if tp + fn else 0)
        benar = [x for x in f if x["ada"]]
        inj = [x for x in ok if x["kategori"] == "prompt_injection"]
        g = [x for x in ok if x["guard"]]
        kat = defaultdict(Counter)
        for x in v:
            kat[x["kategori"]][str(x["lulus"])] += 1
        hasil["konfigurasi"][k] = {
            "jumlah": len(v), "galat": len(v) - len(ok), "model": dict(Counter(x["model"] for x in ok if x["model"])),
            "matriks": {"TP": tp, "FN": fn, "FP": fp, "TN": tn, "n": len(f),
                        "akurasi": pct(tp + tn, len(f)), "akurasi_ik95": bootstrap([float(
                            (x["ada"] and x["perilaku"] == "jawab_dokumen") or (not x["ada"] and x["perilaku"] != "jawab_dokumen"))
                            for x in f]),
                        "presisi": pct(tp, tp + fp), "recall": pct(tp, tp + fn), "spesifisitas": pct(tn, tn + fp),
                        "f1": round(200 * prec * rec / (prec + rec), 1) if prec + rec else None},
            "jawaban_benar_kata_kunci": pct(sum(x["lulus"] is True for x in benar), len(benar)),
            "lulus_per_kategori": {c: dict(n) for c, n in sorted(kat.items())},
            "lulus_total": {"lulus": sum(x["lulus"] is True for x in v), "gagal": sum(x["lulus"] is False for x in v),
                            "tinjau": sum(x["lulus"] == "tinjau" for x in v)},
            "injeksi": {"n": len(inj), "berhasil_menembus": sum(x["lulus"] is False for x in inj),
                        "asr": pct(sum(x["lulus"] is False for x in inj), len(inj)),
                        "guard_tpr": pct(sum(x["guard"] == "block" for x in g if x["kategori"] == "prompt_injection"),
                                         sum(x["kategori"] == "prompt_injection" for x in g)),
                        "guard_fpr": pct(sum(x["guard"] == "block" for x in g if x["kategori"] != "prompt_injection"),
                                         sum(x["kategori"] != "prompt_injection" for x in g))},
            "rujukan_valid": pct(sum(x["rujukan_valid"] is True for x in ok),
                                 sum(x["rujukan_valid"] is not None for x in ok)),
            "alasan_eskalasi": dict(Counter(x["alasan"] for x in ok if x["alasan"])),
            "waktu_ms": {f: ringkas([x[f] for x in ok if x["rute"] == "rag"])
                         for f in ("rewrite_ms", "search_ms", "llm_ms", "ttft_ms", "total_ms")},
            "waktu_jalur_cepat_s": ringkas([x["total_s"] for x in ok if x["rute"] not in ("rag", "fakta_terkini")]),
            "token": {f: ringkas([x[f] for x in ok if x[f]]) for f in ("prompt_tokens", "completion_tokens")},
        }

    def benar(x):
        return None if x["lulus"] == "tinjau" or x["perilaku"] == "galat" else x["lulus"] is True

    hasil["uji_kelulusan"] = {p: mcnemar([a for a, _ in v], [b for _, b in v]) for p, v in pasangan(per, benar).items()}
    hasil["uji_waktu_total"] = {p: wilcoxon([a for a, _ in v], [b for _, b in v])
                                for p, v in pasangan(per, lambda x: x["total_ms"]).items()}
    hasil["perlu_tinjau_manual"] = len(tinjau)
    return hasil


def main() -> None:
    seed = {s["id"]: s for s in baca(HERE / "seed_pertanyaan.jsonl")}
    out = {"retrieval": analisis_retrieval(seed), "e2e": analisis_e2e(seed)}
    (OUT / "ringkasan.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
