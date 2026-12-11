#!/usr/bin/env python3
"""deck.html + a narration take -> one MP4 that keeps the slide animations and carries subtitles.

    python build_talk.py --take take1 --out video/talk.mp4            # with real narration audio
    python build_talk.py --estimate --out video/preview.mp4           # silent, lengths guessed from the text
    python build_talk.py --take take1 --out video/talk.mp4 --only 1-2 # a short check

Why not build_video.py: that one shows a still picture per slide. Here each slide is captured as a frame
sequence while its entrance animation plays, so the figure builds up the way it does in the browser, and
the subtitles are burned in.

Frames are deterministic: every CSS and SVG animation on the slide is paused and its current time is set
explicitly, so a frame at t = 1.40 s is the same on every run.

Subtitles are drawn in the browser too, one picture per cue, and overlaid on the band below the slide.
This ffmpeg has no libass, and burning them in is the point: they travel with the file. The same cues are
written next to the video as an .srt, for a player that prefers its own.

Sends nothing anywhere. Needs ffmpeg, ffprobe and playwright (chromium) on this machine.
"""
import argparse
import json
import math
import pathlib
import re
import statistics
import subprocess
import sys
import tempfile
import wave

HERE = pathlib.Path(__file__).parent
RATE = 48000
PEAK_CEILING = -0.5
CHARS_PER_SECOND = 14.5           # only used by --estimate
SLIDE_W, SLIDE_H = 1280, 720
FIT_W = 1712                      # the slide inside a 1920x1080 frame, leaving a band for the subtitles
SLIDE_TOP = 0
BAND_COLOUR = "0x001428"
CUE_LIMIT = 92                    # characters in one subtitle cue
LINE_LIMIT = 48                   # characters in one subtitle line


def run(cmd, **kw):
    p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, **kw)
    if p.returncode != 0:
        sys.exit("failed: %s\n%s" % (" ".join(str(c) for c in cmd[:6]), p.stderr[-1500:]))
    return p


# ---------------------------------------------------------------- narration
def read_narration(path):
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
    return [(h, re.sub(r"\n{2,}", "\n", "\n".join(ls).strip())) for h, ls in slides]


SENTENCE = re.compile(r"(?<=[.!?])\s+")


def cues(text, limit=CUE_LIMIT):
    """One subtitle cue per sentence; long sentences are cut at a comma or a dash."""
    out = []
    for line in (ln.strip() for ln in text.split("\n")):
        for s in SENTENCE.split(line):
            s = s.strip()
            while len(s) > limit:
                cut, keep = -1, 0
                for sep, k in ((", ", 1), (" — ", 0), ("; ", 1), (": ", 1), (" ", 0)):
                    at = s.rfind(sep, 30, limit)
                    if at > cut:
                        cut, keep = at, k
                if cut < 30:
                    break
                out.append(s[:cut + keep].strip())
                s = s[cut + (keep or 1):].strip()
            if s:
                out.append(s)
    return out


def wrap(cue, limit=LINE_LIMIT):
    lines, cur = [], ""
    for word in cue.split():
        if cur and len(cur) + 1 + len(word) > limit:
            lines.append(cur)
            cur = word
        else:
            cur = (cur + " " + word).strip()
    lines.append(cur)
    if len(lines) > 2:  # balance three short lines into two
        mid = len(cue) // 2
        best, text = None, cue.split()
        for k in range(1, len(text)):
            a, b = " ".join(text[:k]), " ".join(text[k:])
            if max(len(a), len(b)) <= limit + 14 and (best is None or abs(len(a) - mid) < best[0]):
                best = (abs(len(a) - mid), a, b)
        if best:
            lines = [best[1], best[2]]
    return lines


def ts(seconds):
    h, rem = divmod(max(0.0, seconds), 3600)
    m, s = divmod(rem, 60)
    return int(h), int(m), s


def srt_time(seconds):
    h, m, s = ts(seconds)
    ms = int(round(s * 1000))
    return "%02d:%02d:%02d,%03d" % (h, m, ms // 1000, ms % 1000)


def ass_time(seconds):
    h, m, s = ts(seconds)
    return "%d:%02d:%05.2f" % (h, m, s)


def subtitles(rows, out_srt):
    """One cue per sentence, its share of the slide's spoken time proportional to its length."""
    events = []
    for r in rows:
        cs = cues(r["text"])
        total = sum(len(c) for c in cs) or 1
        t = r["voice_from"]
        span = max(0.4, r["voice_to"] - r["voice_from"])
        for c in cs:
            dt = span * len(c) / total
            events.append((t, min(t + dt, r["voice_to"]), c))
            t += dt
    out_srt.write_text("".join(
        "%d\n%s --> %s\n%s\n\n" % (k + 1, srt_time(a), srt_time(b), "\n".join(wrap(c)))
        for k, (a, b, c) in enumerate(events)), encoding="utf-8")
    return events

CUE_HTML = """<!doctype html><meta charset="utf-8"><style>
 html,body{margin:0;background:transparent}
 #b{width:1920px;height:%dpx;display:flex;align-items:center;justify-content:center;
    font:400 34px/1.26 -apple-system,"Helvetica Neue",system-ui,sans-serif;color:#fff;
    text-align:center;padding:0 130px;box-sizing:border-box;-webkit-font-smoothing:antialiased}
</style><div id="b"></div>"""


def draw_cues(texts, band_h, out_dir):
    """One PNG per cue, drawn by the browser so the type matches the deck. -> [path], blank"""
    from playwright.sync_api import sync_playwright
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    with sync_playwright() as p:
        br = p.chromium.launch()
        pg = br.new_page(viewport={"width": 1920, "height": band_h}, device_scale_factor=1)
        pg.set_content(CUE_HTML % band_h)
        blank = out_dir / "blank.png"          # transparent, so the band keeps the padding colour
        pg.screenshot(path=str(blank), omit_background=True)
        for k, t in enumerate(texts):
            pg.eval_on_selector("#b", "(e, t) => { e.textContent = t; }", t)
            path = out_dir / ("c%04d.png" % k)
            pg.screenshot(path=str(path), omit_background=True)
            paths.append(path)
        br.close()
    return paths, blank


# ---------------------------------------------------------------- frames
# Every animation on the active slide, in the browser's own terms. Each element keeps its own
# duration; only the delays are stretched, so a figure builds at the pace of the narration instead
# of being finished in three seconds.
MINE = "document.getAnimations().filter(a => a.effect && a.effect.target && a.effect.target.closest('.slide.active'))"
MAX_DELAY = "() => Math.max(0, ...%s.map(a => a.effect.getTiming().delay || 0)) / 1000" % MINE
STRETCH = """(k) => { %s.forEach(a => { try {
  const d = a.effect.getTiming().delay || 0;
  if (d > 0) a.effect.updateTiming({ delay: d * k });
} catch (e) {} }); }""" % MINE
ANIM_END = ("() => Math.max(0, ...%s.map(a => (a.effect.getTiming().delay || 0) "
            "+ (a.effect.getTiming().duration || 0))) / 1000" % MINE)
FREEZE = """(t) => {
  %s.forEach(a => { try { a.pause(); a.currentTime = t * 1000; } catch (e) {} });
  document.querySelectorAll('svg').forEach(s => { try { s.pauseAnimations(); s.setCurrentTime(t); } catch (e) {} });
}""" % MINE


def build_window(speech, share=0.5, cap=16.0, floor=3.0):
    """How long a slide's figure should take to build, given how long its narration is."""
    return max(floor, min(cap, share * speech))


def capture(deck, rows, fps, out_dir, tail_pad=0.5):
    """One PNG per animation frame of each slide, plus its settled frame. -> {i: ([frames], settled)}"""
    from playwright.sync_api import sync_playwright
    out_dir.mkdir(parents=True, exist_ok=True)
    made = {}
    with sync_playwright() as p:
        br = p.chromium.launch()
        pg = br.new_page(viewport={"width": SLIDE_W, "height": SLIDE_H}, device_scale_factor=1)
        pg.goto(deck.resolve().as_uri())
        pg.wait_for_timeout(400)
        for r in rows:
            i = r["slide"]
            pg.evaluate(f"goSlide({i - 1})")
            pg.wait_for_timeout(60)
            raw = pg.evaluate(MAX_DELAY)
            k = max(1.0, build_window(r["seconds"]) / raw) if raw > 0.05 else 1.0
            pg.evaluate(STRETCH, k)
            seconds = pg.evaluate(ANIM_END) + tail_pad
            r["build_seconds"] = round(seconds, 1)
            r["build_stretch"] = round(k, 2)
            n = max(1, math.ceil(seconds * fps))
            frames = []
            for f in range(n):
                pg.evaluate(FREEZE, f / fps)
                path = out_dir / ("s%02d_%04d.png" % (i, f))
                pg.screenshot(path=str(path))
                frames.append(path)
            pg.evaluate(FREEZE, 10_000.0)  # far past every animation: the settled slide
            settled = out_dir / ("s%02d_last.png" % i)
            pg.screenshot(path=str(settled))
            made[i] = (frames, settled)
            print("  slide %2d: builds over %4.1f s (%4.1f x the deck's own pace), %3d frames"
                  % (i, seconds, k, n), flush=True)
        br.close()
    return made


# ---------------------------------------------------------------- audio
def loudness(path):
    err = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af", "ebur128=peak=true",
                          "-f", "null", "-"], capture_output=True, text=True).stderr
    tail = err[err.rfind("Summary:"):]
    i, pk = re.search(r"I:\s+(-?[\d.]+) LUFS", tail), re.search(r"Peak:\s+(-?[\d.]+) dBFS", tail)
    if not i or not pk:
        sys.exit("could not measure the loudness of %s" % path)
    return float(i.group(1)), float(pk.group(1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--deck", type=pathlib.Path, default=HERE / "deck.html")
    ap.add_argument("--narration", type=pathlib.Path, default=HERE / "narration.md")
    ap.add_argument("--take", type=pathlib.Path, help="the folder make_narration.py wrote")
    ap.add_argument("--estimate", action="store_true", help="no audio: guess each slide's length from its text")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--lead", type=float, default=0.7, help="silence before a slide's first word")
    ap.add_argument("--gap", type=float, default=1.1, help="silence after a slide's last word")
    ap.add_argument("--tail", type=float, default=2.0, help="extra silence at the very end")
    ap.add_argument("--only", default="", help="slides to build, e.g. 1-2")
    ap.add_argument("--keep-frames", action="store_true")
    args = ap.parse_args()

    if not (args.take or args.estimate):
        sys.exit("give --take TAKE_DIR, or --estimate for a silent preview")
    args.out = args.out.resolve()
    if RATE % args.fps:
        sys.exit("--fps must divide %d" % RATE)
    per_frame = RATE // args.fps

    talk = read_narration(args.narration)
    n_all = len(talk)
    which = list(range(1, n_all + 1))
    if args.only:
        a, _, b = args.only.partition("-")
        which = list(range(int(a), int(b or a) + 1))
    rows = [{"slide": i, "heading": talk[i - 1][0], "text": talk[i - 1][1],
             "spoken": len(re.sub(r"\s+", "", talk[i - 1][1]))} for i in which]

    tmp_root = pathlib.Path(tempfile.mkdtemp(prefix="talk_"))
    frames_dir = (HERE / "frames") if args.keep_frames else (tmp_root / "frames")
    work = tmp_root / "work"
    work.mkdir(parents=True)

    # ---- how long each slide lasts, and the sound track -----------------------------
    if args.take:
        wavs = {int(w.stem[1:]): w for w in sorted((args.take / "slides").glob("s[0-9][0-9].wav"))}
        missing = [r["slide"] for r in rows if r["slide"] not in wavs]
        if missing:
            sys.exit("no narration audio for slides %s in %s/slides" % (missing, args.take))
        for r in rows:
            r["lufs"], r["peak"] = loudness(wavs[r["slide"]])
        target = min(statistics.median(r["lufs"] for r in rows),
                     min(r["lufs"] - r["peak"] for r in rows) + PEAK_CEILING)
    track = work / "track.wav"
    clock = 0
    with wave.open(str(track), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        for r in rows:
            if args.take:
                r["gain"] = round(target - r["lufs"], 2)
                conv = work / ("a%02d.wav" % r["slide"])
                run(["ffmpeg", "-v", "error", "-y", "-i", wavs[r["slide"]], "-af", "volume=%sdB" % r["gain"],
                     "-ac", "1", "-ar", RATE, "-c:a", "pcm_s16le", conv])
                with wave.open(str(conv), "rb") as w:
                    data = w.readframes(w.getnframes())
            else:
                data = b"\0\0" * int(RATE * r["spoken"] / CHARS_PER_SECOND)
                r["gain"] = 0.0
            voiced = len(data) // 2
            lead = int(args.lead * RATE)
            after = int((args.gap + (args.tail if r is rows[-1] else 0)) * RATE)
            total = lead + voiced + after
            frames = -(-total // per_frame)
            out.writeframes(b"\0\0" * lead + data + b"\0\0" * (frames * per_frame - lead - voiced))
            r.update(frames=frames, seconds=round(voiced / RATE, 2),
                     shown_from=round(clock / RATE, 3), voice_from=round((clock + lead) / RATE, 3),
                     voice_to=round((clock + lead + voiced) / RATE, 3))
            clock += frames * per_frame
            r["shown_to"] = round(clock / RATE, 3)

    # ---- subtitles -------------------------------------------------------------------
    args.out.parent.mkdir(parents=True, exist_ok=True)
    srt = args.out.with_suffix(".srt")
    events = subtitles(rows, srt)

    # ---- frames ----------------------------------------------------------------------
    print("capturing frames from %s" % args.deck.name)
    shots = capture(args.deck, rows, args.fps, frames_dir)
    seq = work / "seq"
    seq.mkdir()
    k = 0
    for r in rows:
        anim, settled = shots[r["slide"]]
        for f in range(r["frames"]):
            k += 1
            (seq / ("%06d.png" % k)).symlink_to(anim[f] if f < len(anim) else settled)
        r["animation_frames"] = min(len(anim), r["frames"])

    height = 2 * round(FIT_W * SLIDE_H / SLIDE_W / 2)
    band_h = 1080 - SLIDE_TOP - height
    print("drawing %d subtitle cues" % len(events))
    cue_png, blank = draw_cues(["\n".join(wrap(c)) for _, _, c in events], band_h, frames_dir / "cues")
    sub = work / "sub"
    sub.mkdir()
    at = 0
    for f in range(k):                       # one band picture per video frame
        t = (f + 0.5) / args.fps
        while at < len(events) and events[at][1] < t:
            at += 1
        on = at < len(events) and events[at][0] <= t
        (sub / ("%06d.png" % (f + 1))).symlink_to(cue_png[at] if on else blank)

    # ---- one encode: slide frames + subtitle band + sound ----------------------------
    fc = ("[0:v]scale=%d:%d,pad=1920:1080:(ow-iw)/2:%d:color=%s,setsar=1[s];"
          "[s][1:v]overlay=0:%d:format=rgb,format=yuv420p[v]" % (FIT_W, height, SLIDE_TOP, BAND_COLOUR, SLIDE_TOP + height))
    print("encoding %d frames (%s)" % (k, args.out.name))
    run(["ffmpeg", "-v", "error", "-y",
         "-framerate", args.fps, "-i", str(seq.resolve() / "%06d.png"),
         "-framerate", args.fps, "-i", str(sub.resolve() / "%06d.png"),
         "-i", track.resolve(), "-filter_complex", fc, "-map", "[v]", "-map", "2:a",
         "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-r", args.fps,
         "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", "-shortest", args.out])

    # ---- what was made ----------------------------------------------------------------
    paced = [r for r in rows if r["seconds"]]
    med = statistics.median(r["spoken"] / r["seconds"] for r in paced) if paced and args.take else None
    for r in rows:
        flag = ""
        if med:
            r["pace"] = round(r["spoken"] / r["seconds"], 2)
            rel = r["pace"] / med
            if not 0.85 <= rel <= 1.15:
                flag = "  <- %.2f x the median pace: listen to this one first" % rel
        print("  %2d. %7.2f-%7.2f s  voice %6.1f s  anim %3d frames  %s%s"
              % (r["slide"], r["shown_from"], r["shown_to"], r["seconds"], r["animation_frames"],
                 ("%.2f c/s" % r["pace"]) if "pace" in r else "", flag))
    probe = run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", args.out])
    total = float(probe.stdout.strip())
    args.out.with_suffix(".record.json").write_text(json.dumps(
        {"video": args.out.name, "seconds": round(total, 2), "fps": args.fps, "subtitle_cues": len(events),
         "audio": "narration take %s" % args.take if args.take else "silent (--estimate)",
         "median_characters_per_second": round(med, 2) if med else None,
         "slides": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    print("video: %s — %.1f s (%.1f min), %d subtitle cues, subtitles also in %s"
          % (args.out, total, total / 60, len(events), srt.name))
    if abs(total - clock / RATE) > 0.15:
        print("WARNING: the file is %.2f s but the slides add up to %.2f s" % (total, clock / RATE))
    if args.keep_frames:
        print("frames kept in %s" % frames_dir)


if __name__ == "__main__":
    main()
