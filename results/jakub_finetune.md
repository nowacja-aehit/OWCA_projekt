# Porównanie metod

Odcinki: 136 · klatki train/val/test: 129829/14881/29502 (odrzucone przy granicach bloków: 10874) · ocena na próbce: val 3000, test 4000 klatek

## Top-1 accuracy na zbiorze testowym

| metoda | czysty | rozmycie | jpeg q=15 | kadr 60% | ciemniej | mały 160px | bez czołówki | macro F1 | trening | ms/obraz |
|---|---|---|---|---|---|---|---|---|---|---|
| Wyszukiwanie DINOv2 (bez trenowania) | 35.1% | 29.9% | 32.7% | 28.0% | 34.8% | 34.2% | 38.1% | 0.345 | 3 s | 6.6 |
| ResNet-18 douczany w całości | 39.4% | 34.4% | 23.5% | 33.3% | 38.3% | 38.1% | 42.6% | 0.380 | 2262 s | 3.9 |

## Top-5 accuracy

| metoda | czysty | rozmycie | jpeg q=15 | kadr 60% | ciemniej | mały 160px |
|---|---|---|---|---|---|---|
| Wyszukiwanie DINOv2 (bez trenowania) | 48.5% | 43.9% | 47.3% | 41.5% | 48.5% | 47.8% |
| ResNet-18 douczany w całości | 56.0% | 51.7% | 40.8% | 50.6% | 55.3% | 55.3% |

## Najczęstsze pomyłki (czysty test; pełne macierze w results.json)

### Wyszukiwanie DINOv2 (bez trenowania)

| prawda | predykcja | liczba |
|---|---|---|
| S01E03 | S03E17 | 13 |
| S04E33 | S04E32 | 11 |
| S04E30 | S04E31 | 9 |
| S01E10 | S01E11 | 8 |
| S03E17 | S01E03 | 8 |
| S02E11 | S01E16 | 7 |
| S02E08 | S03E35 | 7 |
| S02E39 | S01E01 | 6 |
| S02E13 | S02E16 | 6 |
| S04E15 | S03E34 | 6 |

### ResNet-18 douczany w całości

| prawda | predykcja | liczba |
|---|---|---|
| S04E28 | S04E29 | 14 |
| S04E33 | S04E32 | 12 |
| S04E30 | S04E31 | 11 |
| S03E33 | S03E32 | 9 |
| S01E03 | S03E17 | 9 |
| S03E18 | S04E25 | 8 |
| S01E10 | S01E11 | 8 |
| S03E16 | S04E21 | 6 |
| S04E15 | S03E28 | 6 |
| S04E18 | S04E13 | 6 |

## Uwagi

- „bez czołówki”: test bez klatek oznaczonych jako wspólne dla kilku odcinków (takich klatek w próbce testowej: 349).
- Wyszukiwanie korzysta tylko z klatek treningowych (te same co dla CNN), bez trenowania.
- Czas „trening” dla wyszukiwania to wyliczenie klatek wspólnych (embeddingi są już w indeksie).
