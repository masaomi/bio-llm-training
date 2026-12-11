#!/usr/bin/env python3
"""Narration audio for a slide talk, read by Google's Gemini text-to-speech (default voice: Charon).

    python3 make_narration.py NARRATION.md --out TAKE_DIR [--dry-run] [--only 1-3] [--redo 9,12]
                              [--voice Charon] [--model gemini-3.8-flash-tts] [--style "..."]

NARRATION.md: one "## " heading per slide, in slide order; the text under a heading is what the voice says on
that slide. HTML comments (<!-- ... -->) are not spoken. Text before the first heading is ignored.

What it sends, and where: the text of each slide goes to Google's Gemini API
(generativelanguage.googleapis.com), one request per slide. Nothing else is sent. --dry-run sends nothing.
The API key is read from GEMINI_API_KEY or ~/.config/gemini_api_key. It is never printed and never written.

Every reply is kept as TAKE_DIR/slides/sNN.wav (24 kHz mono, as received) with a record sNN.json beside it:
what was sent (sha256 of the text, model, voice, style) and what came back (seconds, tokens). A slide whose
record matches what would be sent now is not sent again. So a run that a rate limit stopped continues where
it stopped, a changed sentence sends its own slide only, and --redo N makes one slide again (the earlier file
moves to slides/old/). requests.jsonl holds one line per request sent, failed ones included: that is the
count the bill follows.

Standard library only. Needs ffprobe (ffmpeg) on the PATH. Python 3.8 or later.
"""
import argparse
import base64
import datetime
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
KEY_FILE = pathlib.Path.home() / ".config" / "gemini_api_key"
MIN_INTERVAL = 7.0   # seconds between request starts: stays under ten requests a minute


def read_narration(path):
    """-> [(heading, text)] in file order."""
    raw = re.sub(r"<!--.*?-->", "", pathlib.Path(path).read_text(encoding="utf-8"), flags=re.S)
    slides, head, lines = [], None, []
    for line in raw.splitlines():
        if line.startswith("## "):
            if head is not None:
                slides.append((head, lines))
            head, lines = line[3:].strip(), []
        elif head is not None:
            lines.append(line.strip())
    if head is not None:
        slides.append((head, lines))
    out = []
    for head, lines in slides:
        text = "\n".join(lines).strip()
        text = re.sub(r"\n{2,}", "\n", text)
        out.append((head, text))
    return out


def spoken_len(text):
    return len(re.sub(r"\s+", "", text))


def duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "default=nw=1:nk=1", str(path)], check=True, capture_output=True, text=True)
    return float(out.stdout.strip())


def api_key():
    k = os.environ.get("GEMINI_API_KEY", "").strip()
    if not k and KEY_FILE.exists():
        k = KEY_FILE.read_text(encoding="utf-8").strip()
    return k


def number_set(spec, n):
    out = set()
    for part in [p for p in (spec or "").split(",") if p.strip()]:
        a, _, b = part.partition("-")
        lo, hi = int(a), int(b or a)
        if not (1 <= lo <= hi <= n):
            sys.exit("slide numbers run from 1 to %d: %s" % (n, part))
        out |= set(range(lo, hi + 1))
    return out


def quota(body):
    """What a refused request says about the limit it hit (Google's error body), without guessing."""
    try:
        err = json.loads(body).get("error", {})
    except ValueError:
        return {"message": body[:400], "quotas": [], "retry_seconds": None}
    info = {"status": err.get("status"), "message": (err.get("message") or "")[:600], "quotas": [], "retry_seconds": None}
    for d in err.get("details") or []:
        for v in d.get("violations") or []:
            info["quotas"].append({k: v[k] for k in ("quotaId", "quotaMetric", "quotaValue") if v.get(k)})
        m = re.match(r"([\d.]+)s$", str(d.get("retryDelay", "")))
        if m:
            info["retry_seconds"] = float(m.group(1))
    return info


def request(text, args, key):
    """One request. -> (wav bytes, usage, None) or (None, None, {what went wrong})."""
    body = {"model": args.model,
            "input": [{"type": "user_input", "content": [{"type": "text", "text": text,
                       "annotations": [{"type": "speech_metadata", "style": args.style}]}]}],
            "response_format": {"type": "audio"},
            "generation_config": {"speech_config": [{"voice": args.voice}]}}
    req = urllib.request.Request(URL, data=json.dumps(body).encode("utf-8"), method="POST",
                                 headers={"x-goog-api-key": key, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            reply = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return None, None, dict(quota(e.read().decode("utf-8", "replace")), http_status=e.code)
    except Exception as e:  # noqa: BLE001
        return None, None, {"http_status": None, "message": repr(e)[:400], "quotas": [], "retry_seconds": None}
    audio = [c for s in reply.get("steps", []) if s.get("type") == "model_output"
             for c in s.get("content", []) if c.get("type") == "audio"]
    if not audio:
        return None, None, {"http_status": 200, "quotas": [], "retry_seconds": None,
                            "message": "no audio in the reply: " + json.dumps(reply, ensure_ascii=False)[:500]}
    return base64.b64decode(audio[-1]["data"]), reply.get("usage") or {}, None


def tokens(usage, modality):
    for key in ("output_tokens_by_modality", "input_tokens_by_modality"):
        for row in usage.get(key) or []:
            if row.get("modality") == modality:
                return row.get("tokens")
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("narration", type=pathlib.Path)
    ap.add_argument("--out", type=pathlib.Path, required=True, help="the take folder")
    ap.add_argument("--voice", default="Charon")
    ap.add_argument("--model", default="gemini-3.8-flash-tts")
    ap.add_argument("--style", default="calm, clear explanatory narration, unhurried")
    ap.add_argument("--only", default="", help="send only these slides, e.g. 1-3")
    ap.add_argument("--redo", default="", help="make these slides again even if their files are current, e.g. 9,12")
    ap.add_argument("--dry-run", action="store_true", help="say what would be sent; send nothing")
    args = ap.parse_args()

    talk = read_narration(args.narration)
    n = len(talk)
    if not n:
        sys.exit("no '## ' heading in %s" % args.narration)
    empty = [i + 1 for i, (_, t) in enumerate(talk) if not t]
    if empty:
        sys.exit("slides without narration text: %s" % empty)
    only, redo = number_set(args.only, n) or set(range(1, n + 1)), number_set(args.redo, n)
    slides = args.out / "slides"
    log = args.out / "requests.jsonl"

    def want(i):
        return {"slide": i, "text_sha256": hashlib.sha256(talk[i - 1][1].encode("utf-8")).hexdigest(),
                "model": args.model, "voice": args.voice, "style": args.style}

    def current(i):
        wav, rec = slides / ("s%02d.wav" % i), slides / ("s%02d.json" % i)
        if not (wav.exists() and rec.exists()):
            return False
        have = json.loads(rec.read_text(encoding="utf-8"))
        return all(have.get(k) == v for k, v in want(i).items())

    todo = [i for i in sorted(only) if i in redo or not current(i)]
    print("%d slides, voice %s, model %s, style: %s" % (n, args.voice, args.model, args.style))
    print("current: %s; to send: %s" % ([i for i in range(1, n + 1) if current(i)] or "none", todo or "none"))
    if args.dry_run:
        total = 0
        for i in todo:
            c = spoken_len(talk[i - 1][1])
            total += c
            print("  would send slide %2d (%s): %d characters" % (i, talk[i - 1][0][:30], c))
        print("dry run: nothing sent. %d requests and %d characters would go to %s" % (len(todo), total, URL))
        return

    stopped = None
    if todo:
        key = api_key()
        if not key:
            sys.exit("no API key: set GEMINI_API_KEY or put the key (one line) in %s" % KEY_FILE)
        slides.mkdir(parents=True, exist_ok=True)
        last_start, sent = 0.0, 0
        for i in todo:
            text, attempt = talk[i - 1][1], 0
            while True:
                attempt += 1
                wait = MIN_INTERVAL - (time.time() - last_start)
                if wait > 0:
                    time.sleep(wait)
                last_start = time.time()
                data, usage, err = request(text, args, key)
                sent += 1
                took = time.time() - last_start
                line = {"at": datetime.datetime.now().isoformat(timespec="seconds"), "slide": i, "ok": err is None,
                        "request_seconds": round(took, 1)}
                if err is None:
                    line.update(audio_tokens=tokens(usage, "audio"), text_tokens=tokens(usage, "text"), wav_bytes=len(data))
                else:
                    line.update(http_status=err.get("http_status"), message=err.get("message"),
                                quotas=err.get("quotas"), retry_seconds=err.get("retry_seconds"))
                with log.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(line, ensure_ascii=False) + "\n")
                if err is None:
                    break
                status = err.get("http_status")
                daily = any("PerDay" in (q.get("quotaId") or "") for q in err.get("quotas") or [])
                print("  slide %2d: refused (HTTP %s) %s" % (i, status, (err.get("message") or "")[:300]))
                for q in err.get("quotas") or []:
                    print("            limit hit: %s" % q)
                retry = err.get("retry_seconds")
                if status == 429 and not daily and attempt < 3 and (retry is None or retry <= 120):
                    pause = (retry if retry is not None else 30) + 2
                    print("            a per-minute limit: waiting %.0f s, then once more" % pause)
                    time.sleep(pause)
                    continue
                if status in (500, 502, 503, 504, None) and attempt < 3:
                    print("            trying again in %d s" % (15 * attempt))
                    time.sleep(15 * attempt)
                    continue
                stopped = "slide %d was refused (HTTP %s%s)" % (i, status, ", a daily limit" if daily else "")
                break
            if stopped:
                break
            wav, rec = slides / ("s%02d.wav" % i), slides / ("s%02d.json" % i)
            if wav.exists():   # an earlier version of this slide is kept, never overwritten
                old = slides / "old"
                old.mkdir(exist_ok=True)
                stamp = datetime.datetime.fromtimestamp(wav.stat().st_mtime).strftime("%Y%m%d_%H%M%S")
                shutil.move(str(wav), str(old / ("s%02d_%s.wav" % (i, stamp))))
                if rec.exists():
                    shutil.move(str(rec), str(old / ("s%02d_%s.json" % (i, stamp))))
            wav.write_bytes(data)
            secs = duration(wav)
            rec.write_text(json.dumps(dict(want(i), heading=talk[i - 1][0], made_at=line["at"],
                                           spoken_characters=spoken_len(text), seconds=round(secs, 2),
                                           audio_tokens=line["audio_tokens"], text_tokens=line["text_tokens"],
                                           endpoint=URL), indent=1, ensure_ascii=False), encoding="utf-8")
            print("  slide %2d ok: %6.1f s, %3d characters, %.2f characters a second, %s audio tokens, asked for %.0f s"
                  % (i, secs, spoken_len(text), spoken_len(text) / secs, line["audio_tokens"], took), flush=True)
        print("requests sent in this run: %d" % sent)

    missing = [i for i in range(1, n + 1) if not current(i)]
    if stopped:
        print("stopped: %s. Run the same command again to continue; slides already made are kept." % stopped)
    if missing:
        print("not complete: slides %s are missing or older than the text" % missing)
        sys.exit(2)
    print("complete: %d of %d slides are current in %s" % (n, n, slides))


if __name__ == "__main__":
    main()
