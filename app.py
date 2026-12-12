"""Aplikacja: wrzucasz screen z odcinka, dostajesz odcinek i przybliżony moment.

Użycie:  python app.py   ->  http://127.0.0.1:7860
"""
from core import INDEX_PATH, Embedder, EpisodeIndex, fmt_time  # najpierw core: ustawia HF_HOME

import gradio as gr
from PIL import Image

if not INDEX_PATH.exists():
    raise SystemExit("Brak indeksu. Uruchom: python extract_frames.py && python build_index.py")

embedder = Embedder()
index = EpisodeIndex()


def label(ep: str) -> str:
    title = index.titles.get(ep)
    return f"{ep} – {title}" if title else ep


def recognize(img: Image.Image):
    if img is None:
        return "Wrzuć screenshot.", None, []
    ranking, matches = index.identify(embedder.embed([img]), k=20)
    best_ep, conf = ranking[0]
    best = next(m for m in matches if m["episode"] == best_ep)

    lines = [f"## {label(best_ep)}", f"Pewność: **{conf:.0%}**  ·  moment ok. **{fmt_time(best['time'])}**"]
    if best["similarity"] < 0.6:
        lines.append("\n⚠️ Małe podobieństwo do wszystkich klatek – możliwe, że tego odcinka nie ma w bazie.")
    if best["shared"]:
        lines.append("\n⚠️ Ten kadr występuje w kilku odcinkach (np. czołówka) – wynik niepewny.")

    probs = {label(ep): p for ep, p in ranking[:5]}
    gallery = [
        (m["path"], f"{m['episode']} {fmt_time(m['time'])} (sim {m['similarity']:.2f})")
        for m in matches[:8]
    ]
    return "\n".join(lines), probs, gallery


with gr.Blocks(title="Który to odcinek?") as demo:
    gr.Markdown(
        f"# Który to odcinek?\nWrzuć screenshot z odcinka. "
        f"Odcinki w bazie: {len(set(index.episodes))}, klatki: {len(index.episodes)}."
    )
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="pil", label="Screenshot", sources=["upload", "clipboard"])
            btn = gr.Button("Rozpoznaj", variant="primary")
        with gr.Column():
            out_text = gr.Markdown()
            out_probs = gr.Label(label="Ranking odcinków", num_top_classes=5)
    out_gallery = gr.Gallery(label="Najbardziej podobne klatki z bazy", columns=4, height="auto")

    btn.click(recognize, inp, [out_text, out_probs, out_gallery])
    inp.upload(recognize, inp, [out_text, out_probs, out_gallery])

if __name__ == "__main__":
    demo.launch(allowed_paths=[str(INDEX_PATH.parent)])
