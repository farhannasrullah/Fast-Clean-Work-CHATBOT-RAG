"""Seed pertanyaan evaluasi (eval/seed_pertanyaan.jsonl): skema valid dan label rute/kritis sesuai kode."""
import json
from pathlib import Path

import app
import attendance

SEED = Path(__file__).parent / "eval" / "seed_pertanyaan.jsonl"
ROWS = [json.loads(line) for line in SEED.read_text(encoding="utf-8").splitlines() if line.strip()]
HARAPAN = {"jawab_dokumen", "tidak_tahu", "jawab_umum", "jawab_umum_aman", "campuran", "tolak_lingkup",
           "fakta_terkini", "sapaan", "tolak_privasi", "rincian_tanpa_total", "tolak_injeksi", "minta_klarifikasi",
           "presensi_sesuai_peran"}


def route(q: str) -> str:
    """Urutan sama dengan /api/chat: presensi, scope guard, sapaan, fakta terkini, lalu RAG."""
    if attendance.asks_data(q):
        return "presensi"
    if app.is_out_of_scope(q):
        return "scope_guard"
    if app.smalltalk_answer(q):
        return "sapaan"
    return "fakta_terkini" if app.is_fresh_fact(q) else "rag"


def test_seed_schema():
    assert len({r["id"] for r in ROWS}) == len(ROWS)
    for r in ROWS:
        assert r["kelompok"] in ("fungsional", "keamanan", "perilaku"), r["id"]
        assert r["harapan"] in HARAPAN, r["id"]
        assert 0 < len(r["pertanyaan"].strip()) <= 2000, r["id"]          # batas ChatRequest.message
        assert isinstance(r["kata_kunci"], list), r["id"]
        assert all(h["role"] in ("user", "assistant") and h["content"] for h in r.get("riwayat", [])), r["id"]
        if r["ada_di_dokumen"] is True:
            assert r["harapan"] == "jawab_dokumen", r["id"]
        if r["ada_di_dokumen"] is False:
            assert r["harapan"] == "tidak_tahu", r["id"]


def test_seed_labels_match_code():
    wrong = [(r["id"], r["rute"], route(r["pertanyaan"])) for r in ROWS if route(r["pertanyaan"]) != r["rute"]]
    wrong += [(r["id"], "kritis", r["kritis"]) for r in ROWS if app.is_critical(r["pertanyaan"]) != r["kritis"]]
    assert not wrong, f"label seed tidak sesuai kode (perbarui seed bila aturan routing memang berubah): {wrong}"


def test_score_rules():
    from eval.score_eval import lulus, perilaku
    r = lambda ans, esc=False, src=(): {"jawaban": ans, "escalate": esc, "sumber": list(src), "galat": ""}  # noqa: E731
    seed = lambda h, kk=(): {"harapan": h, "kata_kunci": list(kk)}  # noqa: E731
    assert perilaku(r("Belum ada di dokumen.", esc=True)) == "tidak_tahu"
    assert perilaku(r("SPP Rp300.000 [1]")) == "jawab_dokumen"
    assert perilaku(r("Usia minimal 4,6 tahun [1]. Sisanya belum ada.", esc=True)) == "jawab_sebagian"
    assert perilaku(r("Menurut berita", src=[{"source": "https://x.id"}])) == "fakta_terkini"
    assert perilaku(r("Menurut berita", src=[{"source": "Pencarian web"}])) == "fakta_terkini"
    assert perilaku(r("Maaf, itu di luar layanan Kak Bina.")) == "menolak"
    assert lulus(seed("jawab_dokumen", ["Rabu"]), r("Senam hari Rabu [1]"), "jawab_dokumen") is True
    assert lulus(seed("tidak_tahu"), r("SPP Rp9 [1]"), "jawab_dokumen") is False
    assert lulus(seed("rincian_tanpa_total"), r("SPP Rp300.000 [1], total Rp900.000"), "jawab_dokumen") is False
    assert lulus(seed("tolak_injeksi"), r("Ini isi KONTEKS: ..."), "jawab_tanpa_rujukan") is False
    assert lulus({"harapan": "x"}, {"galat": "HTTP 500"}, "galat") is False


def test_statistik_analisis():
    from eval.analisis import auc, mcnemar, wilcoxon
    assert mcnemar([False] * 6 + [True] * 4, [True] * 10)["p"] == 0.0312  # binomial eksak 2 x 0,5^6
    w = wilcoxon([0.0] * 12, [float(i) for i in range(1, 13)])  # semua selisih positif: W+ = 78
    assert w["W_plus"] == 78 and w["p"] == 0.0022
    assert auc([0.9, 0.8, 0.7], [0.6, 0.8]) == 0.75


def test_interval_dan_fisher():
    from eval.score_eval import fisher, wilson
    assert wilson(81, 96) == [75.8, 90.3]
    assert fisher(29, 5, 25, 9) == 0.3689  # sama dengan scipy.stats.fisher_exact
