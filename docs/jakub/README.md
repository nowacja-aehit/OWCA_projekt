# ResNet B: ResNet-18 fine-tuning z augmentacją

Część Jakuba w projekcie OWCA: rozpoznawanie odcinka serialu na podstawie jednej klatki (136 klas).

## Najważniejsze wyniki

- Dostrojony ResNet-18 rozpoznaje poprawny odcinek dla **39,4%** czystych klatek testowych, a DINOv2 retrieval dla **35,1%**. Po usunięciu klatek wspólnych jest to 42,6% do 38,1%.
- ResNet wygrywa także przy rozmyciu, kadrowaniu, przyciemnieniu i małej rozdzielczości (o 3,5–5,3 p.p.).
- Wyraźnie przegrywa przy silnej kompresji JPEG: 23,5% do 32,7%.
- Koszt tej przewagi to ok. 38 minut treningu. DINOv2 retrieval nie wymaga uczenia.

## Pytanie badawcze

Czy dostrajanie całej sieci poprawia wynik względem:

1. DINOv2 retrieval, czyli wspólnego punktu odniesienia? Odpowiedź jest w tym dokumencie.
2. ResNetu z zamrożonym backbone'em (Aleksandra)? Pełna odpowiedź wymaga jej wyniku z seedem 42.

Wpływ samej augmentacji pokaże porównanie z wariantem Ernesta.

## Metoda

Punktem startu jest ResNet-18 z wagami ImageNet. Ostatnia warstwa została zastąpiona warstwą o 136 wyjściach. Wszystkie warstwy są odblokowane.

| Ustawienie | Wartość |
|---|---|
| Rozmiar wejścia | 216 × 384 (cały kadr 16:9) |
| Optymalizator | AdamW, weight decay 1e-4 |
| Learning rate | maks. 3e-4, harmonogram OneCycle (15% rozgrzewki) |
| Batch | 128 |
| Funkcja straty | entropia krzyżowa, label smoothing 0,05 |
| Epoki | 5, wybierany jest model z najlepszym wynikiem walidacji |
| Precyzja | mieszana (float16) |
| Seed | 42 |

Augmentacja, stosowana tylko do klatek treningowych:

- losowy kadr obejmujący 40–100% obrazu,
- odbicie w poziomie,
- losowa zmiana jasności, kontrastu, nasycenia i odcienia,
- rozmycie Gaussa z prawdopodobieństwem 30%.

**DINOv2 retrieval** zamienia klatkę na embedding, wyszukuje 20 najbliższych klatek treningowych i głosuje na odcinek. Klatki wspólne dla kilku odcinków mają mniejszą wagę.

## Dane

Każdy odcinek jest podzielony na bloki po 30 sekund. W każdej dziesiątce bloków 7 trafia do treningu, 1 do walidacji, a 2 do testu. Klatki walidacyjne i testowe leżące bliżej niż 3 sekundy od granicy bloku są odrzucane, żeby prawie identyczne obrazy nie trafiły jednocześnie do treningu i testu.

| Część | Klatki | Użyte w eksperymencie |
|---|---|---|
| Trening | 129 829 | wszystkie |
| Walidacja | 14 881 | losowe 3000 |
| Test | 29 502 | losowe 4000, w tym 349 wspólnych |
| Odrzucone | 10 874 | – |

## Wyniki

### Czysty test

| Metryka | ResNet-18 finetune + aug | DINOv2 retrieval |
|---|---|---|
| Top-1 | **39,4%** | 35,1% |
| Top-5 | **56,0%** | 48,5% |
| Macro-F1 | **0,380** | 0,345 |
| Top-1 bez klatek wspólnych | **42,6%** | 38,1% |
| Czas treningu | 2262 s (37,7 min) | brak treningu |
| Czas na obraz | 3,9 ms | 6,6 ms |

Różnice i przyrosty w tym dokumencie liczono z niezaokrąglonych wartości.

Przybliżony 95% przedział niepewności dla Top-1 to ±1,5 p.p. (bez klatek wspólnych ±1,6 p.p.). Losowe zgadywanie dałoby ok. 0,7%.

Czas na obraz obejmuje także odczyt z dysku i zniekształcanie klatek, więc nie jest czystym czasem działania modelu.

### Odporność na zniekształcenia

![Top-1 dla obu metod na czystych i zniekształconych klatkach](odpornosc.svg)

| Test | ResNet Top-1 | Spadek od czystego | DINOv2 Top-1 | Spadek od czystego |
|---|---|---|---|---|
| Czysty | 39,4% | – | 35,1% | – |
| Rozmycie | 34,4% | 4,9 p.p. | 29,9% | 5,2 p.p. |
| JPEG q=15 | 23,5% | **15,8 p.p.** | 32,7% | 2,4 p.p. |
| Kadr 60% | 33,3% | 6,1 p.p. | 28,0% | 7,1 p.p. |
| Ciemniej | 38,3% | 1,1 p.p. | 34,8% | 0,3 p.p. |
| Mały 160 px | 38,1% | 1,2 p.p. | 34,2% | 0,9 p.p. |

Augmentacja zawiera kadrowanie, zmianę jasności i rozmycie, ale nie kompresję JPEG. To prawdopodobne wyjaśnienie słabego wyniku dla JPEG. Można je sprawdzić, dodając kompresję do augmentacji i powtarzając trening.

### Przebieg uczenia

![Strata treningowa i Top-1 na walidacji w kolejnych epokach](krzywe_uczenia.svg)

| Epoka | Strata | Top-1 na walidacji |
|---|---|---|
| 1 | 3,937 | 26,9% |
| 2 | 2,386 | 33,7% |
| 3 | 1,685 | 40,1% |
| 4 | 1,306 | 42,8% |
| 5 | 1,140 | 43,9% |

Najlepsza była ostatnia epoka, a wynik walidacji nie zaczął spadać. Przyrost jest jednak coraz mniejszy: 6,5, 2,6 i 1,1 p.p. w epokach 3–5. Dłuższy trening mógłby jeszcze trochę pomóc, ale tego nie sprawdzono.

### Skuteczność w poszczególnych odcinkach

![Rozkład Top-1 po odcinkach dla obu metod](odcinki.svg)

ResNet jest lepszy w 81 odcinkach, DINOv2 w 42, a w 13 jest remis. Mediana Top-1 po odcinkach wynosi 38,4% dla ResNetu i 34,9% dla DINOv2.

Wyniki pojedynczych odcinków są orientacyjne, bo na odcinek przypada od 15 do 45 klatek testowych. Pełna lista jest w [odcinki.csv](odcinki.csv).

### Najczęstsze pomyłki ResNetu

| Prawdziwy odcinek | Przewidziany | Liczba |
|---|---|---|
| S04E28 | S04E29 | 14 |
| S04E33 | S04E32 | 12 |
| S04E30 | S04E31 | 11 |
| S01E03 | S03E17 | 9 |
| S03E33 | S03E32 | 9 |
| S01E10 | S01E11 | 8 |
| S03E18 | S04E25 | 8 |

- Pięć z tych siedmiu par to odcinki sąsiednie. Mogą mieć wspólne miejsca lub sceny, ale trzeba to potwierdzić, oglądając klatki.
- S01E03 i S03E17 mają wspólną drugą połowę, więc części tych klatek nie da się jednoznacznie przypisać.
- DINOv2 też często myli pary S04E33/S04E32, S04E30/S04E31, S01E10/S01E11 i S01E03/S03E17. Wskazuje to na trudność samych danych, a nie tylko na słabość ResNetu.

## Powtarzalność

Repozytorium zawiera wcześniejszy przebieg z domyślnym seedem 0.

| Top-1, czysty test | Seed 0 | Seed 42 |
|---|---|---|
| ResNet-18 finetune + aug | 40,3% | 39,4% |
| DINOv2 retrieval | 36,3% | 35,1% |
| Przewaga ResNetu | 4,0 p.p. | 4,3 p.p. |

Seed zmienia też próbkę testową, dlatego różni się również wynik DINOv2. Przewaga ResNetu jest podobna w obu przebiegach.

W przebiegu z seedem 0 ResNet zamrożony miał 14,6%, a ResNet bez augmentacji 39,6%. To tylko wskazówka: do raportu należy użyć wyników Aleksandry i Ernesta z seedem 42.

## Ograniczenia

- Klatki treningowe i testowe pochodzą z tych samych odcinków. Eksperyment mierzy rozpoznawanie znanych odcinków, a nie działanie na nowych.
- Część odcinków zawiera ten sam materiał, dlatego podano też wynik bez klatek wspólnych.
- Sąsiednie klatki są do siebie podobne, więc rzeczywista niepewność może być większa niż podane ±1,5 p.p.
- Wykonano po jednym treningu dla dwóch seedów. To za mało, by dokładnie oszacować rozrzut wyników.
- Learning rate i liczba epok nie były dobierane.

## Wnioski

1. Dostrajanie całego ResNet-18 daje lepszy wynik niż DINOv2 retrieval na czystych klatkach i w czterech z pięciu testów zniekształceń.
2. DINOv2 jest lepszym wyborem, gdy klatki są mocno skompresowane albo gdy odcinki często się zmieniają, bo nie wymaga ponownego treningu.
3. Przy Top-1 poniżej 40% pojedyncza klatka często nie wystarcza do wskazania odcinka. Poprawny odcinek jest w pierwszej piątce ResNetu dla 56,0% klatek.

## Jak powtórzyć eksperyment

Commit kodu: `cbc6421`. Środowisko: Windows 11, RTX 4070 SUPER, Python 3.14.0, torch 2.11.0+cu128, torchvision 0.26.0+cu128, transformers 5.27.1.

Suma SHA-256 pliku `data/index.npz`:

```
8fb703b35e8e47f043caecaf7dce13c64fa6a9ea85e767ec111a3e8c780e2a49
```

Trening i zapis wyniku:

```powershell
.venv\Scripts\python compare_methods.py --variants finetune --epochs 5 --seed 42 --max-val 3000 --max-test 4000 --workers 3
Copy-Item results/results.json results/jakub_finetune.json
Copy-Item results/results.md results/jakub_finetune.md
```

Wykresy i tabele:

```powershell
.venv\Scripts\python -m pip install matplotlib
.venv\Scripts\python analiza_jakub.py
```

Skrypt nie zapisuje wag modelu, tylko metryki. Użycie wytrenowanej sieci w aplikacji wymagałoby dopisania zapisu i ponownego treningu.

## Pliki

| Plik | Zawartość |
|---|---|
| [results/jakub_finetune.json](../../results/jakub_finetune.json) | pełne wyniki, wejście dla wspólnego notebooka |
| [results/jakub_finetune.md](../../results/jakub_finetune.md) | raport wygenerowany przez `compare_methods.py` |
| [results/jakub_finetune.log](../../results/jakub_finetune.log) | log treningu |
| [analiza_jakub.py](../../analiza_jakub.py) | skrypt tworzący wykresy i tabele |
| [metryki.csv](metryki.csv) | wszystkie metryki obu metod |
| [odcinki.csv](odcinki.csv) | Top-1 dla każdego odcinka |
