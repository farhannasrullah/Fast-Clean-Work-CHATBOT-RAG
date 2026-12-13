"""Presensi lewat chat: orang tua hanya anaknya, guru dan admin semua murid, publik tanpa data. Jalankan: pytest"""

from datetime import date
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import app as app_mod
import attendance
import security
from test_sync import FakeFirestore

TODAY = date(2026, 11, 26)  # Kamis
PARENT = {"profile_id": "p-wali", "role": "parent", "rooms": [],
          "children": [{"ids": ["child-1", "1001"], "name": "Budi Santoso"}]}
TEACHER = {"profile_id": "p-guru", "role": "teacher", "rooms": ["room-kelas-a"], "children": []}
TEACHER_B = {"profile_id": "p-guru-b", "role": "teacher", "rooms": ["room-kelas-b"], "children": []}


def row(child_id, name, day="2026-11-26", status="HADIR", jam="07:05:00", **extra):
    room_id = extra.pop("room_id", "room-kelas-a" if child_id == "1001" else "room-kelas-b")
    return {"child_id": child_id, "nama": name, "date": day, "status": status, "check_in_time": jam,
            "room_id": room_id, **extra}


@pytest.fixture
def store(monkeypatch):
    """Firestore presensi palsu berisi dua anak."""
    fake = FakeFirestore()
    for r in (row("1001", "Budi Santoso"), row("1002", "Citra Dewi", status="TERLAMBAT", jam="08:15:00"),
              row("1001", "Budi Santoso", day="2026-11-25", jam="06:55:00")):
        fake.collection("attendance_logs").document(f"{r['date']}_{r['child_id']}").set(r)
    monkeypatch.setattr(attendance, "_db", fake)
    monkeypatch.setattr(attendance, "API_URL", "")
    return fake


def ask(question, user, token="tok"):
    return attendance.reply(question, user, token, today=TODAY)


@pytest.mark.parametrize("question", [
    "anak saya hari ini masuk jam berapa?", "apakah ananda sudah absen?", "siapa yang belum hadir hari ini?",
    "rekap telat minggu ini", "apakah Budi sudah absen?", "kehadiran anak saya kemarin",
    "anak saya sudah pulang?", "anak saya sudah masuk belum?"])
def test_data_questions_are_recognised(question):
    assert attendance.asks_data(question)


@pytest.mark.parametrize("question", [
    "bagaimana cara absen?", "jam berapa batas terlambat?", "apa aturan presensi di sekolah?",
    "apakah orang tua wajib hadir rapat hari ini?", "berapa biaya pendaftaran?",
    "apa syarat anak saya masuk TK A?", "jadwal pelajaran hari ini",
    "anak saya sudah 4 tahun, bisa masuk TK A?", "jam berapa anak saya masuk sekolah?",
    "anak saya belum masuk TK, kapan bisa daftar?"])
def test_general_questions_stay_with_the_documents(question):
    assert not attendance.asks_data(question)


AFTER_ATTENDANCE = [{"role": "user", "content": "anak saya sudah absen?"},
                    {"role": "assistant", "content": attendance.HEADER + "\n\n- Budi: Hadir"}]


@pytest.mark.parametrize("question", ["kalau kemarin?", "terus yang minggu ini?", "kalau tanggal 25 november gimana?"])
def test_date_only_follow_up_stays_on_attendance(store, question):
    assert "06:55" in attendance.reply(question, PARENT, "tok", today=TODAY, history=AFTER_ATTENDANCE)


@pytest.mark.parametrize("question, history", [
    ("libur kemarin kenapa?", AFTER_ATTENDANCE), ("kalau biayanya?", AFTER_ATTENDANCE),
    ("kalau kemarin?", []), ("kalau kemarin?", AFTER_ATTENDANCE + [
        {"role": "user", "content": "biaya?"}, {"role": "assistant", "content": "Rp1"}])])
def test_follow_up_needs_a_date_only_question_right_after_attendance(store, question, history):
    assert attendance.reply(question, PARENT, "tok", today=TODAY, history=history) is None


def test_feature_off_when_no_source_is_configured(monkeypatch):
    monkeypatch.setattr(attendance, "_db", None)
    monkeypatch.setattr(attendance, "API_URL", "")
    assert ask("siapa yang hadir hari ini?", TEACHER) is None


def test_parent_sees_only_own_child(store):
    text = ask("siapa saja yang hadir hari ini?", PARENT)
    assert "Budi" in text and "07:05" in text
    assert "Citra" not in text


def test_parent_naming_another_child_still_sees_only_own(store):
    text = ask("apakah Citra sudah absen hari ini?", PARENT)
    assert "Citra" not in text and "08:15" not in text


def test_parent_is_told_when_own_child_has_no_record(store):
    text = attendance.reply("anak saya sudah absen?", PARENT, "tok", today=date(2026, 11, 27))
    assert "Budi" in text and "belum ada catatan" in text


def test_parent_without_linked_child_sees_nothing(store):
    text = ask("siapa yang hadir hari ini?", {**PARENT, "children": []})
    assert "belum terhubung" in text and "Budi" not in text


@pytest.mark.parametrize("teacher", [TEACHER, TEACHER_B, {**TEACHER, "rooms": []}])
def test_teacher_sees_every_class(store, teacher):
    text = ask("siapa yang hadir hari ini?", teacher)
    assert "Budi" in text and "Citra" in text


def test_teacher_late_list_and_name_filter(store):
    late = ask("siapa yang telat hari ini?", TEACHER_B)
    assert "Citra" in late and "Budi" not in late
    one = ask("apakah Budi sudah absen hari ini?", TEACHER_B)
    assert "Budi" in one and "Citra" not in one


def test_teacher_asking_who_is_absent_is_warned_the_list_is_scans_only(store):
    assert "sudah tercatat" in ask("siapa yang belum hadir hari ini?", TEACHER)


@pytest.mark.parametrize("user", [None, {"profile_id": "x", "role": "guest"}])
def test_public_and_unknown_roles_get_no_data(store, user):
    text = ask("siapa yang hadir hari ini?", user)
    assert "Budi" not in text and "07:05" not in text


def test_yesterday_and_explicit_dates(store):
    assert "06:55" in ask("anak saya kemarin absen jam berapa?", PARENT)
    assert "06:55" in ask("absen anak saya tanggal 25 november", PARENT)
    assert "06:55" in ask("rekap kehadiran anak saya minggu ini", PARENT)


@pytest.mark.parametrize("question", [
    "rekap absen anak saya bulan ini", "absen anak saya minggu lalu", "absen anak saya tanggal 31/2",
    "absen anak saya tanggal 3"])
def test_unsupported_period_is_not_answered_with_today(store, question):
    text = ask(question, PARENT)
    assert "07:05" not in text and "tanggal" in text


def test_backend_rows_override_firestore_without_duplicates(store, monkeypatch):
    monkeypatch.setattr(attendance, "API_URL", "http://backend.test/api/attendance")
    monkeypatch.setattr(attendance, "_from_api", lambda dates, token: [
        {"child_id": "child-1", "nis": "1001", "child_name": "Budi Santoso", "date": "2026-11-26",
         "status": "IZIN", "check_in_time": None}])
    text = ask("absen anak saya hari ini", PARENT)
    assert text.count("Budi") == 1 and "Izin" in text and "07:05" not in text


@pytest.mark.parametrize("field", ["check_in_time", "check_out_time"])
def test_backend_null_clears_time_but_missing_field_preserves_it(store, monkeypatch, field):
    monkeypatch.setattr(attendance, "API_URL", "http://backend.test/api/attendance")
    monkeypatch.setattr(attendance, "_from_firestore", lambda dates: [
        {"child_id": "1001", "date": "2026-11-26", field: "07:05:00"}])
    backend = {"child_id": "1001", "date": "2026-11-26", field: None}
    monkeypatch.setattr(attendance, "_from_api", lambda dates, token: [backend])
    assert attendance._gather(["2026-11-26"], "tok")[0][0][field] is None
    del backend[field]
    assert attendance._gather(["2026-11-26"], "tok")[0][0][field] == "07:05:00"


def test_backend_rows_are_still_scoped_for_parents(store, monkeypatch):
    monkeypatch.setattr(attendance, "API_URL", "http://backend.test/api/attendance")
    monkeypatch.setattr(attendance, "_from_api", lambda dates, token: [
        {"child_id": "child-9", "nis": "9999", "child_name": "Eko", "date": "2026-11-26", "status": "HADIR"}])
    assert "Eko" not in ask("absen anak saya hari ini", PARENT)


def test_parent_does_not_match_another_child_by_same_name(store, monkeypatch):
    monkeypatch.setattr(attendance, "API_URL", "http://backend.test/api/attendance")
    monkeypatch.setattr(attendance, "_from_api", lambda dates, token: [
        {"child_id": "child-9", "nis": "9999", "child_name": "Budi Santoso",
         "date": "2026-11-26", "status": "IZIN"}])
    text = ask("absen anak saya hari ini", PARENT)
    assert text.count("Budi Santoso") == 1 and "Izin" not in text


def _down(*_):
    raise OSError("mati")


def test_one_source_down_is_reported_as_incomplete(store, monkeypatch):
    monkeypatch.setattr(attendance, "API_URL", "http://backend.test/api/attendance")
    monkeypatch.setattr(attendance, "_from_api", _down)
    text = ask("absen anak saya hari ini", PARENT)
    assert "07:05" in text and "belum lengkap" in text


def test_all_sources_down_never_claims_absence(store, monkeypatch):
    monkeypatch.setattr(attendance, "_from_firestore", _down)
    text = ask("absen anak saya hari ini", PARENT)
    assert "belum bisa diambil" in text and "belum ada catatan" not in text


def test_both_sources_down_never_claims_absence(store, monkeypatch):
    monkeypatch.setattr(attendance, "API_URL", "http://backend.test/api/attendance")
    monkeypatch.setattr(attendance, "_from_firestore", _down)
    monkeypatch.setattr(attendance, "_from_api", _down)
    text = ask("absen anak saya hari ini", PARENT)
    assert "belum bisa diambil" in text and "belum ada catatan" not in text


def test_firestore_down_is_reported_as_incomplete(store, monkeypatch):
    monkeypatch.setattr(attendance, "API_URL", "http://backend.test/api/attendance")
    monkeypatch.setattr(attendance, "_from_firestore", _down)
    monkeypatch.setattr(attendance, "_from_api", lambda dates, token: [row("1001", "Budi")])
    text = ask("absen anak saya hari ini", PARENT)
    assert "07:05" in text and "belum lengkap" in text


def test_teacher_sees_every_class_from_the_backend_without_a_limit_notice(store, monkeypatch):
    monkeypatch.setattr(attendance, "_from_firestore", _down)
    monkeypatch.setattr(attendance, "API_URL", "http://backend.test/api/attendance")
    monkeypatch.setattr(attendance, "_from_api", lambda dates, token: [
        row("1001", "Budi Santoso"), row("1002", "Citra Dewi")])
    text = ask("siapa yang hadir hari ini?", TEACHER)
    assert "Budi" in text and "Citra" in text and "kelas yang Anda ampu" not in text


def test_api_call_sends_user_token_and_reads_logs(monkeypatch):
    import io
    seen = []

    def fake(req, timeout):
        seen.append((req.full_url, req.get_header("Authorization")))
        return io.BytesIO(b'{"success":true,"data":{"logs":[{"child_id":"c","date":"2026-11-26"}]}}')
    monkeypatch.setattr(attendance, "urlopen", fake)
    monkeypatch.setattr(attendance, "API_URL", "http://backend.test/api/attendance")
    assert attendance._from_api(["2026-11-26"], "jwt-1") == [{"child_id": "c", "date": "2026-11-26"}]
    assert seen == [("http://backend.test/api/attendance?date=2026-11-26", "Bearer jwt-1")]


@pytest.mark.parametrize("logs", ["", {}, [None]])
def test_invalid_api_logs_are_reported_as_unavailable(monkeypatch, logs):
    import io
    import json

    monkeypatch.setattr(attendance, "_db", None)
    monkeypatch.setattr(attendance, "_configured_firestore", lambda: False)
    monkeypatch.setattr(attendance, "API_URL", "http://backend.test/api/attendance")
    monkeypatch.setattr(attendance, "urlopen", lambda req, timeout: io.BytesIO(
        json.dumps({"data": {"logs": logs}}).encode()))
    text = ask("absen anak saya hari ini", PARENT)
    assert "belum bisa diambil" in text and "belum ada catatan" not in text


def test_attendance_turns_are_removed_before_reaching_the_llm(store):
    history = [{"role": "user", "content": "biaya?"}, {"role": "assistant", "content": "Rp1"},
               {"role": "user", "content": "absen Budi?"},
               {"role": "assistant", "content": ask("absen anak saya hari ini", PARENT)}]
    assert attendance.scrub(history) == history[:2]


def test_session_includes_linked_children(monkeypatch):
    import io
    body = (b'{"data":{"user":{"is_verified":true,"role":"parent","user_id":"u"},"profile":{"profile_id":"p"},'
            b'"children":[{"child_id":"child-1","nis":"1001","child_name":"Budi","room_id":"r"}]}}')
    monkeypatch.setattr(security, "AUTH_VERIFY_URL", "http://backend.test/api/auth/me")
    monkeypatch.setattr(security, "urlopen", lambda req, timeout: io.BytesIO(body))
    assert security._fetch_session("t")["children"] == [{"ids": ["child-1", "1001"], "name": "Budi"}]


def test_teacher_session_includes_its_class_room(monkeypatch):
    import io
    body = (b'{"data":{"user":{"is_verified":true,"role":"teacher","user_id":"u","class_group":"TK-B"},'
            b'"profile":{"profile_id":"p","class_group":"TK-B"},'
            b'"children":[{"child_id":"c","room_id":"room-kelas-a"}]}}')
    monkeypatch.setattr(security, "AUTH_VERIFY_URL", "http://backend.test/api/auth/me")
    monkeypatch.setenv("ROOM_TK_B", "room-kelas-b")
    monkeypatch.setattr(security, "urlopen", lambda req, timeout: io.BytesIO(body))
    assert security._fetch_session("t")["rooms"] == ["room-kelas-b"]


def test_teacher_class_uses_configured_room_id(monkeypatch):
    import io
    body = (b'{"data":{"user":{"is_verified":true,"role":"teacher","user_id":"u"},'
            b'"profile":{"class_group":"TK-A"}}}')
    monkeypatch.setenv("ROOM_TK_A", "custom-room-a")
    monkeypatch.setattr(security, "AUTH_VERIFY_URL", "http://backend.test/api/auth/me")
    monkeypatch.setattr(security, "urlopen", lambda req, timeout: io.BytesIO(body))
    assert security._fetch_session("t")["rooms"] == ["custom-room-a"]


# ---------------- lewat endpoint chat ----------------
@pytest.fixture
def web(monkeypatch, store):
    """SSO aktif; bot palsu mencatat pertanyaan yang sampai ke RAG."""
    asked = []

    def answer(message, history, rid=""):
        asked.append(message)
        return {"answer": "dari dokumen", "sources": []}

    def answer_stream(message, history, rid=""):
        yield {"type": "final", **answer(message, history)}
    for mod in (security, app_mod):
        monkeypatch.setattr(mod, "AUTH_VERIFY_URL", "http://backend.test/api/auth/me")
    monkeypatch.setattr(security, "MAIN_WEB_LOGIN_URL", "http://web.test/login")
    monkeypatch.setattr(security, "_fetch_session", {"tok-wali": PARENT, "tok-guru": TEACHER}.get)
    monkeypatch.setattr(security, "PUBLIC_CHAT", True)
    monkeypatch.setattr(security, "_auth_cache", {})
    monkeypatch.setattr(app_mod, "bot", SimpleNamespace(answer=answer, answer_stream=answer_stream,
                                                        cfg=SimpleNamespace(history_msg_chars=800)))
    return TestClient(app_mod.app, follow_redirects=False), asked


QUESTION = {"message": "siapa yang hadir hari ini?"}


@pytest.mark.parametrize("path", ["/api/chat", "/api/chat/stream"])
def test_chat_answers_attendance_without_the_llm(web, path):
    client, asked = web
    r = client.post(path, json=QUESTION, headers={"Authorization": "Bearer tok-guru"})
    assert r.status_code == 200 and "Data presensi" in r.text
    assert asked == []


def test_public_gets_documents_but_no_attendance(web):
    client, asked = web
    r = client.post("/api/chat", json=QUESTION)
    assert r.status_code == 200 and "Budi" not in r.text and "masuk" in r.json()["answer"].lower()
    assert client.post("/api/chat", json={"message": "berapa biaya?"}).json()["answer"] == "dari dokumen"
    assert asked == ["berapa biaya?"]
    assert client.get("/").status_code == 200
    assert client.get("/?masuk=1").status_code == 303


@pytest.mark.parametrize("path", ["/api/chat", "/api/chat/stream"])
def test_chat_follow_up_is_answered_from_data(web, path):
    client, asked = web
    r = client.post(path, json={"message": "kalau kemarin?", "history": AFTER_ATTENDANCE},
                    headers={"Authorization": "Bearer tok-wali"})
    assert "Data presensi" in r.text and asked == []


def test_public_chat_still_rejects_bad_token_and_protects_admin(web):
    client, _ = web
    assert client.post("/api/chat", json=QUESTION, headers={"Authorization": "Bearer palsu"}).status_code == 401
    assert client.get("/api/stats").status_code in (401, 503)
    assert client.get("/admin").status_code == 303


def test_public_chat_off_by_default_keeps_login_required(web, monkeypatch):
    client, _ = web
    monkeypatch.setattr(security, "PUBLIC_CHAT", False)
    assert client.post("/api/chat", json=QUESTION).status_code == 401


def test_week_is_fetched_in_parallel_and_in_order(monkeypatch):
    import io
    import json
    import threading

    together = threading.Barrier(3, timeout=5)                # gagal bila hari diambil satu per satu

    def fake(req, timeout):
        together.wait()
        day = req.full_url.split("date=")[1]
        return io.BytesIO(json.dumps({"data": {"logs": [{"date": day}]}}).encode())
    monkeypatch.setattr(attendance, "API_URL", "http://backend.test/api/attendance")
    monkeypatch.setattr(attendance, "urlopen", fake)
    days = ["2026-11-23", "2026-11-24", "2026-11-25"]
    assert [r["date"] for r in attendance._from_api(days, "tok")] == days


@pytest.mark.parametrize("question", [
    "apakah anak saya hadir hari senin?", "anak saya hadir 3 des?", "absen anak saya senin lalu",
    "absen anak saya jumat depan"])
def test_unknown_day_is_asked_again_not_answered_with_today(question):
    assert attendance.parse_dates(question, TODAY) is None


def test_weekday_next_to_today_still_means_today():
    assert attendance.parse_dates("hari ini kamis, siapa yang hadir?", TODAY) == ["2026-11-26"]


def test_common_word_in_question_is_not_read_as_a_child_name(store):
    store.collection("attendance_logs").document("x").set(row("1003", "Hari Santoso", status="TERLAMBAT"))
    text = ask("siapa yang terlambat hari ini?", {"profile_id": "p-adm", "role": "admin", "rooms": []})
    assert "Hari Santoso" in text and "Citra" in text


def test_month_in_date_is_not_read_as_a_child_name(store):
    for r in (row("1003", "April Lestari", day="2026-04-03"), row("1004", "Dodi", day="2026-04-03")):
        store.collection("attendance_logs").document(r["child_id"]).set(r)
    text = ask("siapa yang hadir tanggal 3 april?", {"profile_id": "p-adm", "role": "admin", "rooms": []})
    assert "April Lestari" in text and "Dodi" in text



@pytest.mark.parametrize("question, shown, hidden", [
    ("apakah Putri hadir hari ini?", ["Putri Amelia"], ["Hari Santoso", "Citra"]),
    ("apakah Hari hadir hari ini?", ["Hari Santoso"], ["Putri Amelia", "Citra"]),
    ("daftar putra putri yang hadir hari ini", ["Putri Amelia", "Hari Santoso", "Citra"], []),
    ("kehadiran per hari, hari ini", ["Putri Amelia", "Hari Santoso", "Citra"], [])])
def test_teacher_can_still_ask_about_one_child_by_name(store, question, shown, hidden):
    for r in (row("1003", "Putri Amelia"), row("1004", "Hari Santoso")):
        store.collection("attendance_logs").document(r["child_id"]).set(r)
    text = ask(question, {"profile_id": "p-adm", "role": "admin", "rooms": []})
    assert all(n in text for n in shown) and not any(n in text for n in hidden)


def test_record_cleared_by_teacher_is_not_reported_as_attended(store):
    """Backend mengosongkan (bukan menghapus): MENUNGGU tanpa jam masuk = "Belum Tercatat"."""
    doc = store.collection("attendance_logs").document(f"{TODAY.isoformat()}_1001")
    doc.set(row("1001", "Budi Santoso", status="MENUNGGU", jam=None))
    text = ask("siapa yang hadir hari ini?", {"profile_id": "p-adm", "role": "admin", "rooms": []})
    assert "Budi" not in text and "1 tercatat" in text and "Citra" in text


def test_backend_clearing_a_face_record_wins_over_the_face_data(store, monkeypatch):
    cleared = row("1001", "Budi Santoso", status="MENUNGGU", jam=None)
    monkeypatch.setattr(attendance, "API_URL", "http://backend.test/logs")
    monkeypatch.setattr(attendance, "_from_api", lambda dates, token: [cleared])
    text = attendance.reply("siapa yang hadir hari ini?", {"profile_id": "p-adm", "role": "admin", "rooms": []},
                            "token", today=TODAY)
    assert "Budi" not in text and "Citra" in text


# aturan yang sama dengan web utama: perubahan yang paling baru menang
@pytest.mark.parametrize("web_time, web_extra, expected", [
    ("2026-11-26T01:00:00.000Z", {}, "Budi Santoso: Izin"),                       # koreksi wajah lebih baru
    ("2026-11-26T05:00:00.000Z", {}, "Budi Santoso: Hadir · masuk 07:05"),        # perubahan web lebih baru
    ("2026-11-26T01:00:00.000Z", {"status": "MENUNGGU", "check_in_time": None, "snapshot_url": "manual-override"}, None)])
def test_newest_change_wins_between_face_dashboard_and_web(store, monkeypatch, web_time, web_extra, expected):
    store.collection("attendance_logs").document(f"{TODAY.isoformat()}_1001").set(
        row("1001", "Budi Santoso", status="IZIN", is_manual_verified=True, timestamp="2026-11-26T10:00:00+07:00"))
    web = {**row("1001", "Budi Santoso"), "timestamp": web_time, **web_extra}
    monkeypatch.setattr(attendance, "API_URL", "http://backend.test/logs")
    monkeypatch.setattr(attendance, "_from_api", lambda dates, token: [web])
    text = attendance.reply("siapa yang hadir hari ini?", {"profile_id": "p", "role": "admin", "rooms": []},
                            "t", today=TODAY)
    lines = text.splitlines()
    assert f"- {expected}" in lines if expected else "Budi" not in text


def test_face_correction_without_a_time_keeps_the_time_recorded_on_the_web(store, monkeypatch):
    store.collection("attendance_logs").document(f"{TODAY.isoformat()}_1001").set(
        row("1001", "Budi Santoso", is_manual_verified=True, check_in_time=None, timestamp="2026-11-26T10:00:00+07:00"))
    web = {**row("1001", "Budi Santoso", check_in_time="07:45"), "timestamp": "2026-11-26T01:00:00.000Z"}
    monkeypatch.setattr(attendance, "API_URL", "http://backend.test/logs")
    monkeypatch.setattr(attendance, "_from_api", lambda dates, token: [web])
    text = attendance.reply("siapa yang hadir hari ini?", {"profile_id": "p", "role": "admin", "rooms": []},
                            "t", today=TODAY)
    assert "- Budi Santoso: Hadir · masuk 07:45" in text.splitlines()
