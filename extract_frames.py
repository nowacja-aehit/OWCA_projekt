"""MKV -> klatki JPG (domyślnie 1 klatka/s), zapisywane w data/frames/<odcinek>/.

Użycie:  python extract_frames.py [folder_z_filmami] [--fps 1] [--width 384] [--workers 4]
"""
import argparse
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import av

from core import FRAMES_DIR, VIDEOS_DIR, episode_id

DONE = "_done.txt"  # znacznik: odcinek wyciągnięty w całości


def extract(video: Path, out_dir: Path, fps: float, width: int) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    step = 1.0 / fps
    next_t = 0.0
    count = 0
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        height = None
        for frame in container.decode(stream):
            if frame.time is None or frame.time < next_t:
                continue
            if height is None:
                height = round(frame.height * width / frame.width / 2) * 2
            img = frame.reformat(width=width, height=height, format="rgb24").to_image()
            img.save(out_dir / f"{frame.time:08.2f}.jpg", quality=90)
            count += 1
            next_t += step
            while next_t <= frame.time:
                next_t += step
    return count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="?", default=str(VIDEOS_DIR), help="folder przeszukiwany rekurencyjnie")
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--width", type=int, default=384)
    ap.add_argument("--workers", type=int, default=4, help="ile odcinków naraz")
    ap.add_argument("--force", action="store_true", help="nadpisz już wyciągnięte odcinki")
    args = ap.parse_args()

    videos = {}
    for p in sorted(Path(args.videos).rglob("*.mkv")):
        if ".cache" not in p.parts:
            videos.setdefault(episode_id(p.name), p)  # duplikaty tego samego odcinka pomijamy
    if not videos:
        print("Nie znaleziono plików .mkv")
        return

    todo = []
    for ep, v in sorted(videos.items()):
        out = FRAMES_DIR / ep
        if (out / DONE).exists() and not args.force:
            continue
        todo.append((ep, v, out))
    print(f"Odcinków: {len(videos)}, do zrobienia: {len(todo)}")

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(extract_episode, v, out, args.fps, args.width): ep for ep, v, out in todo}
        for k, fut in enumerate(as_completed(futures), 1):
            ep = futures[fut]
            try:
                print(f"[{k}/{len(todo)}] {ep}: {fut.result()} klatek ({time.time() - t0:.0f} s)", flush=True)
            except Exception as e:  # uszkodzony plik nie przerywa całości
                print(f"[{k}/{len(todo)}] {ep}: BŁĄD {e}", flush=True)


def extract_episode(video: Path, out: Path, fps: float, width: int) -> int:
    if out.exists():
        shutil.rmtree(out)  # resztki po przerwanym przebiegu
    n = extract(video, out, fps, width)
    (out / DONE).write_text(str(video), encoding="utf-8")
    return n


if __name__ == "__main__":
    main()
