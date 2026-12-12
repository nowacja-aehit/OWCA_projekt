# Porównanie metod

Odcinki: 136 · klatki train/val/test: 129829/14881/29502 (odrzucone przy granicach bloków: 10874) · ocena na próbce: val 3000, test 4000 klatek

## Top-1 accuracy na zbiorze testowym

| metoda | czysty | rozmycie | jpeg q=15 | kadr 60% | ciemniej | mały 160px | bez czołówki | macro F1 | trening | ms/obraz |
|---|---|---|---|---|---|---|---|---|---|---|
| Wyszukiwanie DINOv2 (bez trenowania) | 36.3% | 30.3% | 34.2% | 28.7% | 36.3% | 35.0% | 39.5% | 0.363 | 2 s | 6.4 |
| ResNet-18 zamrożony (tylko ostatnia warstwa) | 14.6% | 9.8% | 11.3% | 11.9% | 12.7% | 13.8% | 15.9% | 0.136 | 1996 s | 3.6 |
| ResNet-18 douczany w całości | 40.3% | 35.2% | 24.1% | 34.4% | 39.0% | 38.8% | 43.6% | 0.395 | 2216 s | 3.8 |
| ResNet-18 douczany, bez augmentacji | 39.6% | 8.3% | 21.0% | 16.2% | 24.8% | 20.5% | 42.8% | 0.388 | 2163 s | 3.5 |

## Top-5 accuracy

| metoda | czysty | rozmycie | jpeg q=15 | kadr 60% | ciemniej | mały 160px |
|---|---|---|---|---|---|---|
| Wyszukiwanie DINOv2 (bez trenowania) | 50.2% | 45.0% | 48.4% | 43.9% | 50.5% | 49.7% |
| ResNet-18 zamrożony (tylko ostatnia warstwa) | 29.2% | 22.5% | 24.6% | 26.1% | 27.3% | 28.0% |
| ResNet-18 douczany w całości | 57.1% | 51.7% | 41.0% | 51.6% | 56.3% | 55.9% |
| ResNet-18 douczany, bez augmentacji | 57.3% | 18.9% | 36.4% | 31.8% | 43.3% | 36.3% |

## Najczęstsze pomyłki (czysty test; pełne macierze w results.json)

### Wyszukiwanie DINOv2 (bez trenowania)

| prawda | predykcja | liczba |
|---|---|---|
| S01E03 | S03E17 | 18 |
| S03E17 | S01E03 | 18 |
| S03E26 | S04E16 | 8 |
| S02E11 | S01E08 | 7 |
| S03E22 | S02E36 | 6 |
| S02E11 | S01E14 | 6 |
| S02E39 | S01E01 | 6 |
| S03E33 | S03E32 | 6 |
| S04E30 | S04E31 | 5 |
| S01E23 | S02E23 | 5 |

### ResNet-18 zamrożony (tylko ostatnia warstwa)

| prawda | predykcja | liczba |
|---|---|---|
| S04E30 | S04E31 | 11 |
| S04E17 | S04E08 | 7 |
| S02E11 | S01E14 | 7 |
| S03E26 | S02E22 | 7 |
| S04E32 | S04E33 | 6 |
| S02E39 | S04E20 | 6 |
| S03E22 | S02E13 | 6 |
| S01E26 | S02E36 | 5 |
| S03E08 | S03E33 | 5 |
| S01E02 | S01E10 | 5 |

### ResNet-18 douczany w całości

| prawda | predykcja | liczba |
|---|---|---|
| S03E17 | S01E03 | 14 |
| S01E03 | S03E17 | 11 |
| S04E30 | S04E31 | 9 |
| S04E33 | S04E32 | 8 |
| S03E33 | S03E32 | 8 |
| S01E19 | S02E08 | 7 |
| S04E28 | S04E29 | 6 |
| S02E11 | S01E08 | 6 |
| S03E22 | S04E25 | 6 |
| S02E35 | S02E25 | 6 |

### ResNet-18 douczany, bez augmentacji

| prawda | predykcja | liczba |
|---|---|---|
| S01E03 | S03E17 | 17 |
| S03E17 | S01E03 | 14 |
| S03E33 | S03E32 | 11 |
| S04E28 | S04E29 | 8 |
| S04E33 | S04E32 | 8 |
| S04E30 | S04E31 | 7 |
| S02E11 | S01E08 | 7 |
| S02E39 | S01E01 | 6 |
| S02E12 | S01E07 | 6 |
| S02E07 | S03E27 | 6 |

## Uwagi

- „bez czołówki”: test bez klatek oznaczonych jako wspólne dla kilku odcinków (takich klatek w próbce testowej: 354).
- Wyszukiwanie korzysta tylko z klatek treningowych (te same co dla CNN), bez trenowania.
- Czas „trening” dla wyszukiwania to wyliczenie klatek wspólnych (embeddingi są już w indeksie).
