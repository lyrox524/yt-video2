#!/usr/bin/env python3
"""tts_edge.py shots.csv outdir [--voice en-US-AndrewNeural] [--rate -4%] [--pitch +0Hz] [--only N]
Free, natural-sounding Microsoft Edge neural voices. Same output as tts_kokoro.py:
outdir/NNN.wav (24 kHz mono, +0.25 s pause) and outdir/timings.json.
Needs: pip install edge-tts   (and ffmpeg/ffprobe installed). Needs internet."""
import argparse, asyncio, csv, json, os, subprocess, tempfile

ap = argparse.ArgumentParser()
ap.add_argument("csv"); ap.add_argument("outdir")
ap.add_argument("--voice", default="en-US-AndrewNeural")
ap.add_argument("--rate", default="-4%")
ap.add_argument("--pitch", default="+0Hz")
ap.add_argument("--only", type=int, default=None)
a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True)
import edge_tts

tpath = os.path.join(a.outdir, "timings.json")
timings = json.load(open(tpath)) if os.path.exists(tpath) else {}
rows = list(csv.DictReader(open(a.csv, newline="", encoding="utf-8")))

async def one(r):
    i = int(r["id"])
    text = (r.get("speech") or r["narration"]).strip()
    with tempfile.TemporaryDirectory() as td:
        mp3 = os.path.join(td, "x.mp3")
        for attempt in range(4):
            try:
                await edge_tts.Communicate(text, a.voice, rate=a.rate, pitch=a.pitch).save(mp3)
                break
            except Exception as e:
                if attempt == 3: raise
                await asyncio.sleep(2 + attempt * 2)
        wav = os.path.join(a.outdir, f"{i:03d}.wav")
        subprocess.check_call(["ffmpeg", "-y", "-loglevel", "error", "-i", mp3, "-ar", "24000", "-ac", "1",
                               "-af", "apad=pad_dur=0.25", wav])
    d = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                      "-of", "csv=p=0", wav]).decode().strip())
    timings[str(i)] = round(d, 3)
    print(f"shot {i}: {timings[str(i)]}s", flush=True)

async def main():
    for r in rows:
        if a.only is not None and int(r["id"]) != a.only: continue
        await one(r)
        json.dump(timings, open(tpath, "w"), indent=1)

asyncio.run(main())
print(f"total {sum(timings.values()):.1f}s")
