"""Wspólne elementy: ścieżki, model embeddingów (DINOv2), indeks i wyszukiwanie."""
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Modele trzymamy w projekcie (dysk D:), bo na C: brakuje miejsca.
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache" / "torch"))

import numpy as np
import torch
from PIL import Image

# Folder z plikami MKV (przeszukiwany rekurencyjnie); można nadpisać zmienną VIDEOS_DIR.
VIDEOS_DIR = Path(os.environ.get("VIDEOS_DIR", r"C:\Users\j0now\OneDrive\Seriale_Filmy\projekt"))
if not VIDEOS_DIR.exists():
    VIDEOS_DIR = ROOT

DATA = ROOT / "data"
FRAMES_DIR = DATA / "frames"
INDEX_PATH = DATA / "index.npz"
TITLES_PATH = ROOT / "episodes.json"  # opcjonalnie: {"S01E01": "Tytuł", ...}

MODEL_NAME = "facebook/dinov2-base"
# Klatki 16:9 bez przycinania: 16x28 łatek po 14 px.
INPUT_HW = (224, 392)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

EPISODE_RE = re.compile(r"S(\d{1,2})E(\d{1,3})", re.IGNORECASE)


def episode_id(name: str) -> str:
    m = EPISODE_RE.search(name)
    if not m:
        return Path(name).stem
    return f"S{int(m.group(1)):02d}E{int(m.group(2)):02d}"


def load_titles() -> dict:
    if TITLES_PATH.exists():
        return json.loads(TITLES_PATH.read_text(encoding="utf-8"))
    return {}


def fmt_time(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 60:02d}:{s % 60:02d}"


def preprocess(img: Image.Image) -> torch.Tensor:
    """PIL -> znormalizowany tensor 3 x 224 x 392 (bez przycinania kadru)."""
    img = img.convert("RGB").resize((INPUT_HW[1], INPUT_HW[0]), Image.BICUBIC)
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
    return (x - MEAN) / STD


class Embedder:
    def __init__(self, device: str | None = None):
        from transformers import AutoModel

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(MODEL_NAME, dtype=dtype).to(self.device).eval()
        self.dtype = dtype

    def embed(self, images: list[Image.Image]) -> np.ndarray:
        return self.embed_tensor(torch.stack([preprocess(im) for im in images]))

    @torch.inference_mode()
    def embed_tensor(self, x: torch.Tensor) -> np.ndarray:
        """x: N x 3 x 224 x 392 z preprocess()."""
        x = x.to(self.device, self.dtype)
        tokens = self.model(pixel_values=x).last_hidden_state
        # Token CLS (globalny opis) + średnia z łatek (szczegóły sceny).
        feat = torch.cat([tokens[:, 0], tokens[:, 1:].mean(dim=1)], dim=1).float()
        feat = torch.nn.functional.normalize(feat, dim=1)
        return feat.cpu().numpy()


def vote(vals, idx, episodes, shared) -> list[tuple[str, float]]:
    """Głosowanie k najbliższych klatek -> ranking (odcinek, udział) malejąco."""
    scores: dict[str, float] = {}
    for s, i in zip(vals, idx):
        # Klatki wspólne dla wielu odcinków (czołówka, napisy) mają małą wagę.
        w = 0.1 if shared[i] else 1.0
        # Wyostrzenie: liczą się głównie bardzo podobne klatki.
        ep = str(episodes[i])
        scores[ep] = scores.get(ep, 0.0) + w * float(np.exp((s - 1.0) * 20))
    total = sum(scores.values()) or 1.0
    return sorted(((ep, sc / total) for ep, sc in scores.items()), key=lambda t: -t[1])


def best_other_episode_sim(emb: np.ndarray, episodes: np.ndarray, device: str) -> np.ndarray:
    """Dla każdej klatki: największe podobieństwo do klatki z INNEGO odcinka."""
    e = torch.from_numpy(emb).to(device, torch.float16 if device == "cuda" else torch.float32)
    codes = torch.from_numpy(np.unique(episodes, return_inverse=True)[1]).to(device)
    out = torch.empty(len(emb), device=device)
    for i in range(0, len(emb), 1024):
        sims = (e[i : i + 1024] @ e.T).float()
        sims[codes[i : i + 1024, None] == codes[None, :]] = -1.0
        out[i : i + 1024] = sims.max(dim=1).values
    return out.cpu().numpy()


class EpisodeIndex:
    def __init__(self, path: Path = INDEX_PATH, device: str | None = None):
        d = np.load(path, allow_pickle=False)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.emb = torch.from_numpy(d["embeddings"]).to(self.device, dtype)
        self.episodes = d["episodes"]
        self.times = d["times"]
        self.paths = d["paths"]
        self.shared = d["shared"]
        self.titles = load_titles()

    def search(self, query: np.ndarray, k: int = 20):
        q = torch.from_numpy(query).to(self.device, self.emb.dtype)
        sims = (q @ self.emb.T).float()
        vals, idx = sims.topk(min(k, self.emb.shape[0]), dim=1)
        return vals.cpu().numpy(), idx.cpu().numpy()

    def identify(self, query: np.ndarray, k: int = 20):
        """Zwraca ranking odcinków dla jednego zapytania (embedding 1 x D)."""
        vals, idx = self.search(query, k)
        vals, idx = vals[0], idx[0]
        ranking = vote(vals, idx, self.episodes, self.shared)
        matches = [
            {
                "episode": str(self.episodes[i]),
                "time": float(self.times[i]),
                "similarity": float(s),
                "path": str(ROOT / self.paths[i]),
                "shared": bool(self.shared[i]),
            }
            for s, i in zip(vals, idx)
        ]
        return ranking, matches
