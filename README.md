# Który to odcinek?

Wrzucasz screenshot, a aplikacja mówi, z którego odcinka pochodzi i z której minuty.

Jak to działa: z plików MKV wyciągana jest 1 klatka na sekundę, każda klatka zamienia się
w wektor (embedding z DINOv2, bez trenowania), a zapytanie szuka najbardziej podobnych klatek
i głosuje na odcinek. Klatki występujące w wielu odcinkach (czołówka, napisy) są wykrywane
automatycznie i dostają małą wagę.

## Uruchomienie

Projekt leży w `D:\Projekt` (SSD), klatki w `D:\Projekt\data\frames`. Filmy są czytane z
`C:\Users\j0now\OneDrive\Seriale_Filmy\projekt` (zmiana: `VIDEOS_DIR` w `core.py` albo
zmienna środowiskowa `VIDEOS_DIR`). Aktualnie: 136 odcinków, 185 086 klatek.

```powershell
.venv\Scripts\python extract_frames.py      # MKV -> data/frames/<SxxEyy>/ (--workers 4: 4 odcinki naraz, ~40 min)
.venv\Scripts\python build_index.py         # embeddingi -> data/index.npz (~6 min)
.venv\Scripts\python app.py                 # http://127.0.0.1:7860
.venv\Scripts\python evaluate.py --n 200    # test skuteczności aplikacji
.venv\Scripts\python compare_methods.py    # klasyfikator kontra wyszukiwanie -> results/results.md
```

## Porównanie metod (część badawcza)

`compare_methods.py` porównuje na tym samym podziale:

- wyszukiwanie najbliższego sąsiada na embeddingach DINOv2 (bez trenowania),
- ResNet-18 z zamrożonym szkieletem (uczona tylko ostatnia warstwa),
- ResNet-18 douczany w całości,
- ResNet-18 douczany bez augmentacji (wpływ augmentacji).

Podział jest chronologiczny wewnątrz odcinków: bloki po 30 s, w każdej dziesiątce bloków
7 do treningu, 1 do walidacji i 2 do testu, a klatki val/test w odległości do 3 s od granicy
bloku są odrzucane. Bez tego sąsiednie, prawie identyczne klatki trafiłyby do treningu i testu,
a wynik wyszedłby sztucznie bliski 100%. Test powtarzany jest na zniekształconych kopiach
(rozmycie, JPEG, kadrowanie, przyciemnienie, mała rozdzielczość). Raport: top-1 (top-5 przy
ponad 5 odcinkach), macro F1, macierze pomyłek, czas treningu i predykcji.

Nowy odcinek: wrzuć MKV do folderu z filmami (nazwa musi zawierać `SxxEyy`, wielkość liter
bez znaczenia), potem ponownie uruchom `extract_frames.py` (zrobi tylko nowe odcinki) i
`build_index.py`. Tytuły odcinków są opcjonalne, w `episodes.json`:
`{"S01E01": "Tytuł", "S01E22": "Tytuł"}`.

Instalacja od zera: `python -m venv .venv`, potem torch z
`--index-url https://download.pytorch.org/whl/cu128` i `pip install -r requirements.txt`.

## Pliki

- `core.py` – model embeddingów, indeks, głosowanie
- `extract_frames.py` – dekodowanie MKV przez PyAV (ffmpeg nie jest potrzebny)
- `build_index.py` – embeddingi i wykrywanie klatek wspólnych
- `app.py` – aplikacja Gradio
- `evaluate.py` – losowe momenty spomiędzy klatek z indeksu + zniekształcenia
- `compare_methods.py` – porównanie klasyfikatora CNN i wyszukiwania

## Uwagi o danych (136 odcinków)

Niektóre pliki zawierają ten sam materiał, więc ich klatek nie da się jednoznacznie przypisać:

- S01E03 i S03E17 mają wspólną całą drugą połowę (ok. 10:00–22:00).
- S01E01 ↔ S02E39 i S01E26 ↔ S03E04 mają duże wspólne fragmenty.
- S02E11 i S03E35 składają się z urywków wielu innych odcinków (prawdopodobnie odcinki
  z teledyskami lub składanki).

`build_index.py` oznacza takie klatki jako wspólne, a aplikacja pokazuje wtedy ostrzeżenie.
W sprawozdaniu warto o tym wspomnieć przy analizie błędów: to najczęstsze pomyłki w
`results/results.md`.
