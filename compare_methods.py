"""Porównanie: klasyfikator ResNet-18 (zamrożony / douczany) kontra wyszukiwanie
najbliższego sąsiada na embeddingach DINOv2, na tym samym podziale chronologicznym.

Podział: każdy odcinek dzielony jest na bloki po 30 s; w każdej dziesiątce bloków
7 idzie do treningu, 1 do walidacji, 2 do testu (wzór przesunięty losowo dla każdego
odcinka, żeby czołówka trafiała czasem do testu). Klatki val/test bliżej niż 3 s od
granicy bloku są odrzucane, żeby sąsiednie, prawie identyczne klatki nie trafiły
jednocześnie do treningu i testu.

Klatki czytane są z dysku partiami (DataLoader), więc skaluje się do całego serialu.
Walidacja i test są losowymi próbkami (--max-val, --max-test), żeby testy ze
zniekształceniami nie trwały godzinami.

Wymaga: extract_frames.py i build_index.py.
Użycie:  python compare_methods.py [--epochs 5] [--variants frozen finetune finetune_noaug]
Wyniki:  results/results.md, results/results.json
"""
import argparse
import json
import random
import time
import zlib

from core import INDEX_PATH, ROOT, Embedder, best_other_episode_sim, vote

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision.transforms import v2

from evaluate import DISTORTIONS

RESULTS = ROOT / "results"
BLOCK, GAP = 30.0, 3.0
FRAME_HW = (216, 384)
VARIANTS = {
    "frozen": dict(name="ResNet-18 zamrożony (tylko ostatnia warstwa)", frozen=True, aug=True, lr=1e-3),
    "finetune": dict(name="ResNet-18 douczany w całości", frozen=False, aug=True, lr=3e-4),
    "finetune_noaug": dict(name="ResNet-18 douczany, bez augmentacji", frozen=False, aug=False, lr=3e-4),
}
_NORM = [v2.ToDtype(torch.float32, scale=True), v2.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
TF_PLAIN = v2.Compose([v2.ToImage(), v2.Resize(FRAME_HW, antialias=True), *_NORM])
TF_AUG = v2.Compose([
    v2.ToImage(),
    v2.RandomResizedCrop(FRAME_HW, scale=(0.4, 1.0), ratio=(1.4, 2.2), antialias=True),
    v2.RandomHorizontalFlip(),
    v2.ColorJitter(0.4, 0.4, 0.3, 0.02),
    v2.RandomApply([v2.GaussianBlur(9, sigma=(0.1, 3.0))], p=0.3),
    *_NORM,
])


# ---------- dane ----------

def make_split(episodes: np.ndarray, times: np.ndarray) -> np.ndarray:
    shift = np.array([zlib.crc32(e.encode()) % 10 for e in episodes])
    block = ((times // BLOCK).astype(int) + shift) % 10
    split = np.where(block < 7, "train", np.where(block == 7, "val", "test")).astype(object)
    pos = times % BLOCK
    near_edge = (pos < GAP) | (pos > BLOCK - GAP)
    split[(split != "train") & near_edge] = "drop"
    return split.astype(str)


class Frames(Dataset):
    """Klatki z dysku. mode: "aug" | "plain" | "pil"; distortion: nazwa z DISTORTIONS."""

    def __init__(self, paths, labels, mode="plain", distortion=None, seed=0):
        self.paths, self.labels, self.mode = list(paths), np.asarray(labels), mode
        self.distortion, self.seed = distortion, seed

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = Image.open(ROOT / self.paths[i]).convert("RGB")
        if self.distortion:
            random.seed(self.seed * 1_000_003 + i)  # to samo zniekształcenie dla każdej metody
            im = DISTORTIONS[self.distortion](im)
        if self.mode == "pil":
            return im, int(self.labels[i])
        return (TF_AUG if self.mode == "aug" else TF_PLAIN)(im), int(self.labels[i])


def collate_pil(batch):
    return [x for x, _ in batch], [y for _, y in batch]


# Na Windows każdy worker to osobny proces z własnym torch (~1.5 GB pamięci wirtualnej),
# więc liczba workerów jest mała i ustawiana jednym parametrem.
WORKERS = 3


def loader(ds, batch, shuffle=False, workers=None, persistent=False):
    collate = collate_pil if ds.mode == "pil" else None  # funkcja modułu: workery na Windows ją picklują
    workers = WORKERS if workers is None else workers
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=workers,
                      persistent_workers=persistent and workers > 0, pin_memory=True, collate_fn=collate)


# ---------- CNN ----------

def build_resnet(n_classes: int, frozen: bool) -> nn.Module:
    m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    if frozen:
        for p in m.parameters():
            p.requires_grad = False
    m.fc = nn.Linear(m.fc.in_features, n_classes)
    return m


@torch.inference_mode()
def cnn_predict(model, dl, device) -> np.ndarray:
    model.eval()
    out = []
    for xb, _ in dl:
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            out.append(model(xb.to(device, non_blocking=True)).float().softmax(1).cpu())
    return torch.cat(out).numpy()


def train_cnn(cfg, ds_train, dl_val, y_val, n_classes, epochs, device, batch=128):
    model = build_resnet(n_classes, cfg["frozen"]).to(device).to(memory_format=torch.channels_last)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=1e-4)
    dl = loader(ds_train, batch, shuffle=True, persistent=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=epochs * len(dl), pct_start=0.15)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    best_acc, best_state, history = -1.0, None, []

    t0 = time.time()
    for ep in range(epochs):
        # Zamrożony szkielet: BatchNorm zostaje w trybie eval (statystyki z ImageNet).
        model.train(not cfg["frozen"])
        total_loss, n = 0.0, 0
        for xb, yb in dl:
            xb = xb.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            yb = yb.to(device, non_blocking=True)
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                loss = nn.functional.cross_entropy(model(xb), yb, label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total_loss += loss.item() * len(yb)
            n += len(yb)
        val_acc = float((cnn_predict(model, dl_val, device).argmax(1) == y_val).mean())
        history.append({"epoch": ep + 1, "loss": total_loss / n, "val_acc": val_acc})
        print(f"    epoka {ep + 1}/{epochs}: loss {total_loss / n:.4f}, val acc {val_acc:.1%} "
              f"({time.time() - t0:.0f} s)", flush=True)
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, history, time.time() - t0


# ---------- metryki ----------

def metrics(probs: np.ndarray, y: np.ndarray, n_classes: int, mask=None) -> dict:
    if mask is not None:
        probs, y = probs[mask], y[mask]
    pred = probs.argmax(1)
    cm = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(cm, (y, pred), 1)
    tp = np.diag(cm).astype(float)
    denom = cm.sum(0) + cm.sum(1)
    present = cm.sum(1) > 0
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    out = {"n": int(len(y)), "top1": float((pred == y).mean()) if len(y) else float("nan"),
           "macro_f1": float(f1[present].mean()) if present.any() else float("nan"),
           "confusion": cm.tolist()}
    if n_classes > 5 and len(y):
        top5 = np.argsort(-probs, axis=1)[:, :5]
        out["top5"] = float((top5 == y[:, None]).any(1).mean())
    return out


def retrieval_probs(index_emb, index_ep, index_shared, queries, classes, device, k=20) -> np.ndarray:
    e = torch.from_numpy(index_emb).to(device, torch.float16)
    col = {c: j for j, c in enumerate(classes)}
    probs = np.zeros((len(queries), len(classes)), dtype=np.float32)
    for s in range(0, len(queries), 1024):
        q = torch.from_numpy(queries[s : s + 1024]).to(device, torch.float16)
        vals, idx = (q @ e.T).float().topk(min(k, len(index_emb)), dim=1)
        vals, idx = vals.cpu().numpy(), idx.cpu().numpy()
        for r in range(len(vals)):
            for ep, p in vote(vals[r], idx[r], index_ep, index_shared):
                probs[s + r, col[ep]] = p
    return probs


def top_confusions(cm, classes, n=10):
    cm = np.array(cm)
    np.fill_diagonal(cm, 0)
    flat = np.argsort(-cm, axis=None)[:n]
    return [(classes[i // len(classes)], classes[i % len(classes)], int(cm.flat[i])) for i in flat if cm.flat[i] > 0]


# ---------- raport ----------

def write_report(res: dict, classes: list[str]):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "results.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    dist = list(DISTORTIONS)
    sp = res["split"]
    L = ["# Porównanie metod", "",
         f"Odcinki: {len(classes)} · klatki train/val/test: {sp['train']}/{sp['val']}/{sp['test']} "
         f"(odrzucone przy granicach bloków: {sp['drop']}) · ocena na próbce: "
         f"val {res['n_val']}, test {res['n_test']} klatek", "",
         "## Top-1 accuracy na zbiorze testowym", "",
         "| metoda | " + " | ".join(dist) + " | bez czołówki | macro F1 | trening | ms/obraz |",
         "|---" * (len(dist) + 5) + "|"]
    for m in res["methods"].values():
        r = m["test"]
        L.append(f"| {m['name']} | " + " | ".join(f"{r[d]['top1']:.1%}" for d in dist)
                 + f" | {m['test_unique']['top1']:.1%} | {r['czysty']['macro_f1']:.3f}"
                 + f" | {m['train_seconds']:.0f} s | {m['ms_per_image']:.1f} |")
    if len(classes) > 5:
        L += ["", "## Top-5 accuracy", "", "| metoda | " + " | ".join(dist) + " |", "|---" * (len(dist) + 1) + "|"]
        L += [f"| {m['name']} | " + " | ".join(f"{m['test'][d]['top5']:.1%}" for d in dist) + " |"
              for m in res["methods"].values()]
    L += [""]
    if len(classes) <= 12:
        L += ["## Macierze pomyłek (czysty test; wiersze = prawda, kolumny = predykcja)", ""]
        for m in res["methods"].values():
            cm = m["test"]["czysty"]["confusion"]
            L += [f"### {m['name']}", "", "| | " + " | ".join(classes) + " |", "|---" * (len(classes) + 1) + "|"]
            L += [f"| **{c}** | " + " | ".join(str(v) for v in row) + " |" for c, row in zip(classes, cm)]
            L.append("")
    else:
        L += ["## Najczęstsze pomyłki (czysty test; pełne macierze w results.json)", ""]
        for m in res["methods"].values():
            L += [f"### {m['name']}", "", "| prawda | predykcja | liczba |", "|---|---|---|"]
            L += [f"| {a} | {b} | {c} |" for a, b, c in top_confusions(m["test"]["czysty"]["confusion"], classes)]
            L.append("")
    L += ["## Uwagi", "",
          f"- „bez czołówki”: test bez klatek oznaczonych jako wspólne dla kilku odcinków "
          f"(takich klatek w próbce testowej: {res['test_shared']}).",
          "- Wyszukiwanie korzysta tylko z klatek treningowych (te same co dla CNN), bez trenowania.",
          "- Czas „trening” dla wyszukiwania to wyliczenie klatek wspólnych (embeddingi są już w indeksie)."]
    (RESULTS / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--max-val", type=int, default=3000)
    ap.add_argument("--max-test", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3, help="procesy wczytujące klatki")
    args = ap.parse_args()
    global WORKERS
    WORKERS = args.workers
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(args.seed)

    d = np.load(INDEX_PATH)
    episodes, times, paths, shared_all, emb_all = d["episodes"], d["times"], d["paths"], d["shared"], d["embeddings"]
    classes = sorted(set(episodes.tolist()))
    y_all = np.searchsorted(classes, episodes)
    split = make_split(episodes, times)
    counts = {s: int((split == s).sum()) for s in ["train", "val", "test", "drop"]}
    print(f"Podział: {counts}", flush=True)
    tr = np.where(split == "train")[0]
    va = np.where(split == "val")[0]
    te = np.where(split == "test")[0]
    va = np.sort(rng.choice(va, min(args.max_val, len(va)), replace=False))
    te = np.sort(rng.choice(te, min(args.max_test, len(te)), replace=False))
    y_val, y_test = y_all[va], y_all[te]
    unique_mask = ~shared_all[te]
    res = {"classes": classes, "split": counts, "n_val": int(len(va)), "n_test": int(len(te)),
           "test_shared": int((~unique_mask).sum()), "methods": {}}

    # --- wyszukiwanie (DINOv2) ---
    print("\n== Wyszukiwanie najbliższego sąsiada (DINOv2) ==", flush=True)
    t0 = time.time()
    idx_emb, idx_ep = emb_all[tr], episodes[tr]
    idx_shared = best_other_episode_sim(idx_emb, idx_ep, device) >= 0.93
    build_s = time.time() - t0
    embedder = Embedder(device)
    test_res, t_inf = {}, 0.0
    for name in DISTORTIONS:
        t0 = time.time()
        if name == "czysty":
            q = emb_all[te]  # te same klatki, embedding już policzony w indeksie
        else:
            dl = loader(Frames(paths[te], y_test, "pil", name, args.seed), 64)
            q = np.concatenate([embedder.embed(ims) for ims, _ in dl])
        probs = retrieval_probs(idx_emb, idx_ep, idx_shared, q, classes, device)
        if name != "czysty":
            t_inf += time.time() - t0
        test_res[name] = metrics(probs, y_test, len(classes))
        if name == "czysty":
            uniq = metrics(probs, y_test, len(classes), unique_mask)
        print(f"  {name}: top-1 {test_res[name]['top1']:.1%}", flush=True)
    res["methods"]["retrieval"] = {"name": "Wyszukiwanie DINOv2 (bez trenowania)", "test": test_res,
                                   "test_unique": uniq, "train_seconds": build_s,
                                   "ms_per_image": 1000 * t_inf / (len(te) * (len(DISTORTIONS) - 1))}
    del embedder, idx_emb, emb_all, q
    torch.cuda.empty_cache()

    # --- CNN ---
    dl_val = loader(Frames(paths[va], y_val), 256, workers=0)  # w głównym procesie: bez dodatkowej pamięci
    for key in args.variants:
        cfg = VARIANTS[key]
        print(f"\n== {cfg['name']} ==", flush=True)
        ds_train = Frames(paths[tr], y_all[tr], "aug" if cfg["aug"] else "plain")
        model, hist, train_s = train_cnn(cfg, ds_train, dl_val, y_val, len(classes), args.epochs, device)
        test_res, t_inf = {}, 0.0
        for name in DISTORTIONS:
            t0 = time.time()
            probs = cnn_predict(model, loader(Frames(paths[te], y_test, "plain", name, args.seed), 256), device)
            t_inf += time.time() - t0
            test_res[name] = metrics(probs, y_test, len(classes))
            if name == "czysty":
                uniq = metrics(probs, y_test, len(classes), unique_mask)
            print(f"  {name}: top-1 {test_res[name]['top1']:.1%}", flush=True)
        res["methods"][key] = {"name": cfg["name"], "test": test_res, "test_unique": uniq, "history": hist,
                               "train_seconds": train_s,
                               "ms_per_image": 1000 * t_inf / (len(te) * len(DISTORTIONS))}
        del model
        torch.cuda.empty_cache()
        write_report(res, classes)  # zapis po każdym wariancie

    write_report(res, classes)
    print(f"\nRaport: {RESULTS / 'results.md'}")


if __name__ == "__main__":
    main()
