#!/usr/bin/env python3
"""Render documentary from scenes.txt + images. Usage:
python3 render.py --imgs DIR --out out.mp4 [--audio narration.mp3] [--w 1920] [--limit SEC] [--total 859.6]
Images are DIR/<n>.jpg. Hard cuts, mostly static framing, mild push-ins, bold white callouts."""
import argparse, os, subprocess, sys
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from multiprocessing import Pool

FPS = 24
FONT = "/usr/share/fonts/opentype/inter/Inter-Black.otf"


def parse(path, total):
    sc = []
    for ln in open(path, encoding="utf-8"):
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        txt = ""
        if "|" in ln:
            ln, txt = [x.strip() for x in ln.split("|", 1)]
        p = ln.split()
        t, f = float(p[0]), int(p[1])
        mode = p[2] if len(p) > 2 else "s"
        sc.append(dict(t=t, f=f, mode=mode, txt=txt))
    sc[0]["t"] = 0.0
    for i, s in enumerate(sc):
        s["end"] = sc[i + 1]["t"] if i + 1 < len(sc) else total
    return sc


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def make_overlay(text, W, H):
    """RGBA overlay: dark navy panel + white uppercase text, bottom-left."""
    if not text:
        return None
    size = int(H * 0.075)
    font = ImageFont.truetype(FONT, size)
    maxw = int(W * 0.8)
    while font.getlength(text) > maxw and size > 20:
        size -= 2
        font = ImageFont.truetype(FONT, size)
    tw = int(font.getlength(text))
    padx, pady = int(size * 0.6), int(size * 0.35)
    pw, ph = tw + 2 * padx, size + 2 * pady
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    x0, y0 = int(W * 0.05), int(H * 0.80) - ph // 2
    d.rectangle([x0, y0, x0 + pw, y0 + ph], fill=(6, 12, 28, 225))
    d.rectangle([x0, y0, x0 + int(size * 0.14), y0 + ph], fill=(70, 150, 255, 255))
    d.text((x0 + padx, y0 + pady - int(size * 0.08)), text, font=font, fill=(255, 255, 255, 255))
    a = np.asarray(ov).astype(np.float32)
    return a[..., :3], a[..., 3:] / 255.0


def view(mode, k, n, dur_s, base_z=1.0):
    """returns (cx, cy, z) for local frame k."""
    if mode.startswith("z:"):
        cx, cy, z0, z1 = [float(v) for v in mode[2:].split(",")]
        u = k / max(n - 1, 1)
        return cx, cy, z0 + (z1 - z0) * ease(u)
    if mode.startswith("c:"):
        cx, cy, z = [float(v) for v in mode[2:].split(",")]
        return cx, cy, z
    u = k / max(n - 1, 1)
    if mode == "i":
        return .5, .5, 1 + .08 * ease(u)
    if mode == "o":
        return .5, .5, 1.08 - .08 * ease(u)
    if mode == "p":
        return .5, .5, 1 + .12 * ease(k / FPS)
    return .5, .5, 1.0


def render_chunk(args):
    scenes, imgdir, W, H, out, f0 = args
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
           "-pix_fmt", "yuv420p", out]
    pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    cache = {}
    for s in scenes:
        a, b = round(s["t"] * FPS), round(s["end"] * FPS)
        n = max(b - a, 1)
        img = cv2.imread(os.path.join(imgdir, f"{s['f']}.jpg"))
        ih, iw = img.shape[:2]
        # base view: fill 16:9
        bvw = min(iw, ih * 16 / 9)
        bvh = bvw * 9 / 16
        ov = make_overlay(s["txt"], W, H)
        for k in range(n):
            cx, cy, z = view(s["mode"], k, n, n / FPS)
            vw, vh = bvw / z, bvh / z
            x0 = min(max(cx * iw - vw / 2, 0), iw - vw)
            y0 = min(max(cy * ih - vh / 2, 0), ih - vh)
            sc = W / vw
            M = np.float32([[sc, 0, -x0 * sc], [0, sc, -y0 * sc]])
            fr = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_AREA if sc < 0.5 else cv2.INTER_CUBIC)
            if ov is not None:
                t = k / FPS
                tin, tout = 0.35, min(n / FPS - 0.15, 0.35 + 2.8)
                if tin <= t <= tout:
                    al = ease((t - tin) / 0.18) * ease((tout - t) / 0.12 + 0.0001)
                    rgb, am = ov
                    dy = int((1 - ease((t - tin) / 0.18)) * H * 0.02)
                    if dy:
                        rgb = np.roll(rgb, dy, axis=0)
                        am = np.roll(am, dy, axis=0)
                    am = am * al
                    fr = (fr[..., ::-1] * (1 - am) + rgb * am)[..., ::-1].astype(np.uint8)
            pr.stdin.write(np.ascontiguousarray(fr).tobytes())
    pr.stdin.close()
    pr.wait()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imgs", required=True)
    ap.add_argument("--scenes", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "scenes.txt"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--audio")
    ap.add_argument("--w", type=int, default=1920)
    ap.add_argument("--total", type=float, default=859.6)
    ap.add_argument("--limit", type=float, default=0)
    a = ap.parse_args()
    W = a.w
    H = W * 9 // 16
    sc = parse(a.scenes, a.total)
    if a.limit:
        sc = [s for s in sc if s["t"] < a.limit]
        sc[-1]["end"] = min(sc[-1]["end"], a.limit)
    half = len(sc) // 2
    # balance by duration
    tot = sc[-1]["end"]
    half = next(i for i, s in enumerate(sc) if s["t"] >= tot / 2)
    parts = [sc[:half], sc[half:]]
    tmp = a.out + ".part"
    jobs = [(p, a.imgs, W, H, f"{tmp}{i}.mp4", 0) for i, p in enumerate(parts) if p]
    with Pool(2) as pool:
        outs = pool.map(render_chunk, jobs)
    lst = tmp + ".txt"
    open(lst, "w").write("".join(f"file '{os.path.abspath(o)}'\n" for o in outs))
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst]
    if a.audio:
        cmd += ["-i", a.audio, "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest"]
    else:
        cmd += ["-c:v", "copy"]
    cmd += [a.out]
    subprocess.check_call(cmd)
    for o in outs:
        os.remove(o)
    os.remove(lst)
    print("done", a.out)


if __name__ == "__main__":
    main()
