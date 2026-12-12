"""Embeddingi wszystkich klatek z data/frames -> data/index.npz.

Oznacza też klatki "wspólne" (czołówka, napisy końcowe, powtarzane ujęcia),
czyli takie, które mają bardzo podobną klatkę w innym odcinku.

Użycie:  python build_index.py [--batch 128] [--workers 8] [--shared-threshold 0.93]
"""
import argparse
import time

from core import FRAMES_DIR, INDEX_PATH, ROOT, Embedder, best_other_episode_sim, preprocess

import numpy as np
from PIL import Image
from torch.utils.data import DataLoader, Dataset


class FrameFiles(Dataset):
    def __init__(self, files):
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return preprocess(Image.open(self.files[i]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--shared-threshold", type=float, default=0.93)
    args = ap.parse_args()

    # Tylko odcinki wyciągnięte w całości (ze znacznikiem _done.txt).
    files = sorted(f for d in FRAMES_DIR.iterdir() if (d / "_done.txt").exists() for f in d.glob("*.jpg"))
    if not files:
        print("Brak klatek. Najpierw uruchom extract_frames.py")
        return
    print(f"{len(files)} klatek z {len({f.parent.name for f in files})} odcinków", flush=True)

    embedder = Embedder()
    dl = DataLoader(FrameFiles(files), batch_size=args.batch, num_workers=args.workers, pin_memory=True)
    chunks, done, t0 = [], 0, time.time()
    for x in dl:
        chunks.append(embedder.embed_tensor(x))
        done += len(x)
        if len(chunks) % 20 == 0 or done == len(files):
            print(f"  {done}/{len(files)} ({done / (time.time() - t0):.0f} kl./s)", flush=True)
    emb = np.concatenate(chunks).astype(np.float32)
    episodes = np.array([f.parent.name for f in files])
    times = np.array([float(f.stem) for f in files], dtype=np.float32)
    paths = np.array([f.relative_to(ROOT).as_posix() for f in files])

    best_other = best_other_episode_sim(emb, episodes, embedder.device)
    shared = best_other >= args.shared_threshold
    print(f"Klatki wspólne dla wielu odcinków: {shared.sum()} ({shared.mean():.1%})")

    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(INDEX_PATH, embeddings=emb, episodes=episodes, times=times, paths=paths,
             shared=shared, best_other=best_other.astype(np.float32))
    print(f"Zapisano {INDEX_PATH}")


if __name__ == "__main__":
    main()
