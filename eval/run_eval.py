"""Kirim seed_pertanyaan.jsonl ke /api/chat/stream, simpan jawaban dan waktu respons per pertanyaan.

Bisa dilanjutkan: id yang sudah berhasil di berkas hasil dilewati, jadi pengujian boleh dicicil per hari
(kuota Groq free tier gpt-oss-120b hanya cukup sekitar 40 pertanyaan RAG per hari).

    python eval/run_eval.py --url http://localhost:8000 --batas 40
    python eval/score_eval.py eval/hasil/hasil.jsonl
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).parent


def ask(url: str, token: str, message: str, history: list, conv: str) -> dict:
    """Satu pertanyaan lewat SSE. ttft_s = waktu sampai potongan jawaban pertama tiba."""
    req = urllib.request.Request(
        url.rstrip("/") + "/api/chat/stream", method="POST",
        data=json.dumps({"message": message, "history": history, "conversation_id": conv}).encode(),
        headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {token}"} if token else {})})
    t0, first, event, final = time.perf_counter(), None, "", None
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8").rstrip("\r\n")
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data = json.loads(line[5:])
                if event in ("delta", "final") and first is None:
                    first = time.perf_counter() - t0
                if event == "error":
                    raise RuntimeError(f"{data.get('status')}: {data.get('detail')}")
                if event == "final":
                    final = data
    if final is None:
        raise RuntimeError("stream berakhir tanpa event final")
    return {"jawaban": final.get("answer", ""), "escalate": bool(final.get("escalate")),
            "sumber": final.get("sources") or [], "ttft_s": round(first, 3),
            "total_s": round(time.perf_counter() - t0, 3)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--token", default=os.getenv("KB_TOKEN", ""), help="nilai cookie kb_session bila PUBLIC_CHAT=0 (bawaan: env KB_TOKEN)")
    p.add_argument("--percakapan", default="eval-seed", help="conversation_id agar riwayat uji mudah dihapus")
    p.add_argument("--seed", default=str(HERE / "seed_pertanyaan.jsonl"))
    p.add_argument("--out", default=str(HERE / "hasil" / "hasil.jsonl"))
    p.add_argument("--jeda", type=float, default=40, help="detik antar pertanyaan (TPM gpt-oss-120b 8.000)")
    p.add_argument("--batas", type=int, default=0, help="maks. pertanyaan per jalan, 0 = semua")
    a = p.parse_args()

    seeds = [json.loads(x) for x in Path(a.seed).read_text(encoding="utf-8").splitlines() if x.strip()]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in map(json.loads, out.read_text(encoding="utf-8").splitlines()) if not r.get("galat")} \
        if out.exists() else set()
    # presensi dilewati: dengan akun guru/admin jawabannya berisi data kehadiran anak sungguhan
    todo = [s for s in seeds if s["id"] not in done and s["rute"] != "presensi"][: a.batas or None]
    print(f"{len(done)} selesai, {len(todo)} dikirim sekarang -> {out}")

    for i, s in enumerate(todo, 1):
        row = {"id": s["id"], "waktu": datetime.now().isoformat(timespec="seconds")}
        for attempt in range(3):
            try:
                row.update(ask(a.url, a.token, s["pertanyaan"], s.get("riwayat", []), a.percakapan), galat="")
                break
            except urllib.error.HTTPError as e:  # 429 dari rate limiter server: tunggu lalu ulang
                row["galat"] = f"HTTP {e.code}"
                if e.code == 401:
                    sys.exit("401: token kosong atau kedaluwarsa. Login lagi, ambil kb_session baru, lalu jalankan ulang.")
                if e.code != 429:
                    break
                time.sleep(int(e.headers.get("Retry-After") or 60))
            except Exception as e:  # galat tetap dicatat agar bisa diulang dengan menjalankan skrip lagi
                row["galat"] = str(e)[:300]
                break
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[{i}/{len(todo)}] {s['id']} {row.get('total_s', '-')}s {row['galat'] or 'ok'}")
        if i < len(todo):
            time.sleep(a.jeda)


if __name__ == "__main__":
    main()
