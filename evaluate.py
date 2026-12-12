"""Test skuteczności: losowe momenty z plików MKV (przesunięte o 0.5 s względem
klatek w indeksie, więc identycznych klatek w bazie nie ma) + zniekształcenia.

Użycie:  python evaluate.py [folder_z_filmami] [--n 100]
"""
import argparse
import random
from pathlib import Path

import av
from PIL import Image, ImageEnhance, ImageFilter

from core import VIDEOS_DIR, Embedder, EpisodeIndex, episode_id

DISTORTIONS = {
    "czysty": lambda im: im,
    "rozmycie": lambda im: im.filter(ImageFilter.GaussianBlur(3)),
    "jpeg q=15": lambda im: _jpeg(im, 15),
    "kadr 60%": lambda im: _crop(im, 0.6),
    "ciemniej": lambda im: ImageEnhance.Brightness(im).enhance(0.5),
    "mały 160px": lambda im: im.resize((160, 90)),
}


def _jpeg(im, q):
    import io
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=q)
    return Image.open(buf).convert("RGB")


def _crop(im, frac):
    w, h = im.size
    cw, ch = int(w * frac), int(h * frac)
    x, y = random.randint(0, w - cw), random.randint(0, h - ch)
    return im.crop((x, y, x + cw, y + ch))


def grab(video: Path, t: float) -> Image.Image:
    with av.open(str(video)) as c:
        s = c.streams.video[0]
        c.seek(int(t / s.time_base), stream=s, backward=True)
        for f in c.decode(s):
            if f.time >= t:
                return f.to_image().resize((960, 540))
    raise RuntimeError("nie udało się pobrać klatki")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="?", default=str(VIDEOS_DIR))
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed)

    videos = sorted(p for p in Path(args.videos).rglob("*.mkv") if ".cache" not in p.parts)
    embedder, index = Embedder(), EpisodeIndex()
    hits = {d: 0 for d in DISTORTIONS}
    hits_unique = {d: 0 for d in DISTORTIONS}
    n_unique = 0
    time_err = []

    for i in range(args.n):
        v = random.choice(videos)
        true_ep = episode_id(v.name)
        with av.open(str(v)) as c:
            dur = c.duration / 1e6
        t = random.randint(5, int(dur) - 5) + 0.5
        frame = grab(v, t)
        imgs = [fn(frame) for fn in DISTORTIONS.values()]
        embs = embedder.embed(imgs)
        unique_here = None
        for (name, _), e in zip(DISTORTIONS.items(), embs):
            ranking, matches = index.identify(e[None], k=20)
            ok = ranking[0][0] == true_ep
            hits[name] += ok
            if name == "czysty":
                unique_here = not matches[0]["shared"]
                if ok:
                    best = next(m for m in matches if m["episode"] == true_ep)
                    time_err.append(abs(best["time"] - t))
            if unique_here:
                hits_unique[name] += ok
        n_unique += bool(unique_here)
        print(f"\r  {i + 1}/{args.n}", end="", flush=True)
    print("\n")
    print(f"{'zniekształcenie':<14} {'top-1 (wszystkie)':>18} {'top-1 (bez wspólnych)':>22}")
    for d in DISTORTIONS:
        print(f"{d:<14} {hits[d] / args.n:>18.1%} {hits_unique[d] / max(n_unique, 1):>22.1%}")
    if time_err:
        time_err.sort()
        print(f"\nBłąd czasu (czysty, trafione): mediana {time_err[len(time_err) // 2]:.1f} s")
    print(f"Zapytania z kadrem wspólnym (czołówka itp.): {args.n - n_unique}/{args.n}")


if __name__ == "__main__":
    main()
