"""Halaman Perbaiki Jawaban: dokumen FAQ dari pertanyaan yang tidak terjawab / dinilai kurang tepat."""

from types import SimpleNamespace

import pytest

import app as app_mod
import firestore_store as fs
import ops
import security
from rag_quality import structured_chunks
from test_sync import client, db, sso  # noqa: F401  (fixture Firestore & SSO tiruan)

ADM = {"x-admin-token": "rahasia-panjang"}
ASKED = "ada antar jemput"


def test_faq_entry_replaces_same_question_and_keeps_hand_written_parts():
    hand = "# Jawaban Sekolah\n\nCatatan admin.\n\n## Jam berapa masuk?\nPukul 07.30.\n\n# Lain\nJangan hilang.\n"
    text = ops.faq_upsert(hand, "Apakah ada antar jemput?", "Belum ada.", ASKED, "13 Desember 2026")
    text = ops.faq_upsert(text, "apakah ada antar jemput", "# Sudah ada.\nHubungi TU.", "", "14 Desember 2026")
    assert "Belum ada." not in text and text.count("## ") == 2
    assert all(part in text for part in ("Catatan admin.", "Pukul 07.30.", "# Lain\nJangan hilang."))
    assert "\n# Sudah" not in text                         # baris jawaban tidak boleh jadi judul baru
    known = ops.faq_lookup(text)
    assert known[ops._norm_question(ASKED)]["answer"] == "Sudah ada.\nHubungi TU."   # pertanyaan asli tetap dikenali
    chunk = [c for c in structured_chunks(text, 800, 150, app_mod.chunk_text) if "Hubungi TU" in c]
    assert chunk and "antar jemput" in chunk[0]            # tanya & jawab satu potongan


@pytest.fixture
def faq_bot(monkeypatch, db, tmp_path):
    monkeypatch.setattr(security, "ADMIN_TOKEN", "rahasia-panjang")
    cfg = SimpleNamespace(docs_dir=tmp_path / "docs", archive_dir=tmp_path / "arsip", max_upload_files=5)
    monkeypatch.setattr(app_mod, "bot", SimpleNamespace(cfg=cfg, store=SimpleNamespace(chunks=[])))
    monkeypatch.setattr(app_mod, "reindex", lambda force=False: app_mod.index_status.done(1))
    monkeypatch.setattr(app_mod, "cached_stats", lambda days: {
        "top_escalated": [{"q": ASKED, "n": 3}], "questions_logged": True,
        "feedback": {"recent_down": [{"ts": "2026-12-13T01:00:00+00:00", "q": "<12 karakter>", "a": None, "comment": "sudah naik"}]}})
    app_mod.admin_per_ip._hits.clear()
    yield cfg
    app_mod.admin_per_ip._hits.clear()                     # batas 10/menit dipakai test lain juga


def save(answer, question="Apakah ada antar jemput?", headers=ADM):
    return client.post("/api/faq", headers=headers, json={"question": question, "answer": answer, "asked": ASKED})


def test_saved_answer_goes_into_knowledge_base_and_is_marked_done(faq_bot):
    before = client.get("/api/fix", headers=ADM).json()
    assert before["unanswered"] == [{"q": ASKED, "n": 3, "fix": None}]
    assert before["downvoted"][0]["q"] is None and before["downvoted"][0]["comment"] == "sudah naik"
    assert save("Belum ada.").status_code == 200
    assert "Belum ada." in (faq_bot.docs_dir / ops.FAQ_NAME).read_text(encoding="utf-8")
    assert b"Belum ada." in fs.kb_read(ops.FAQ_NAME)                    # bertahan saat deploy ulang
    after = client.get("/api/fix", headers=ADM).json()["unanswered"][0]
    assert after["fix"] == {"question": "Apakah ada antar jemput?", "answer": "Belum ada."}


def test_faq_requires_admin_and_real_text(faq_bot, sso):
    assert client.get("/api/fix").status_code == 401
    assert save("x", headers={}).status_code == 401
    assert save("x", headers={"Authorization": "Bearer tok-wali"}).status_code == 403
    assert save("   ").status_code == 400 and save("x", question="##").status_code == 400
    assert client.get("/admin/perbaiki", headers={"Authorization": "Bearer tok-wali"}).status_code == 403
    assert client.get("/admin/perbaiki", headers={"Authorization": "Bearer tok-admin"}).status_code == 200


def test_busy_indexing_is_reported_not_queued(faq_bot):
    app_mod._upload_lock.acquire()
    try:
        assert save("Belum ada.").status_code == 409
    finally:
        app_mod._upload_lock.release()


def test_old_answers_are_not_lost_when_local_file_is_missing(faq_bot, monkeypatch):
    old = ops.faq_upsert("", "Jam berapa masuk?", "Pukul 07.30.", "", "1 Desember 2026")
    fs.kb_upsert(ops.FAQ_NAME, old.encode(), "p-admin")                # ada di Firestore, belum dimuat ke disk
    with monkeypatch.context() as m:
        m.setattr(fs, "kb_read", lambda name, coll=fs.KNOWLEDGE: None)
        assert save("Belum ada.").status_code == 503                   # tidak terbaca: jangan ditimpa
    assert save("Belum ada.").status_code == 200
    text = (faq_bot.docs_dir / ops.FAQ_NAME).read_text(encoding="utf-8")
    assert "Pukul 07.30." in text and "Belum ada." in text


def test_downvoted_answer_is_in_stats(tmp_path):
    store = ops.FeedbackStore(tmp_path / "f.jsonl")
    store.add({"rating": "down", "q": "biaya seragam", "a": "Rp 1", "comment": ""})
    assert ops.compute_stats([], store)["feedback"]["recent_down"][0]["a"] == "Rp 1"
