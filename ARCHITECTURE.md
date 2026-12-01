# Mapa projektu

## Katalogi

| Katalog | Odpowiedzialność |
|---|---|
| `pipelines/dane/` | Metadane, ekstrakcja, ROI, strona podziału i przygotowanie zbioru YOLO. |
| `pipelines/anotacje/` | Eksport, import, edycja ramek i przegląd brakujących oznaczeń z CV. |
| `pipelines/detekcja_swin/` | Trening zwykły i CV, ocena, błędy, predykcja, tracking oraz XAI. |
| `pipelines/detekcja_pasnikow/` | Trening, ocena i predykcja paśników. |
| `pipelines/kontakt_i_jedzenie/` | Kontakt świnia–paśnik oraz przygotowanie i klasyfikacja jedzenia. |
| `pipelines/eksperymenty/` | Przegląd i porównanie zapisanych eksperymentów. |
| `services/` | Wspólne funkcje; bez zmiany ich publicznych importów. |
| `configs/` | Ustawienia; `settings.ROOT` wskazuje katalog projektu. |
| `data/` | Rejestry, klatki, anotacje, paczki importu/eksportu i źródła nagrań. |
| `results/` | Treningi, oceny, predykcje i rejestr wybranych eksperymentów. |
| `tests/` | Istniejące testy, uruchamiane na osobne żądanie. |
| `docs/` | Instrukcje i opis wyników. |

Nazwy istniejących plików zachowano. Wagi w `pipelines/*.pt` i `models/` pozostają
na dotychczasowych ścieżkach; notebooki korzystają z wag startowych przez `settings.ROOT`.
Pliki `.backup` i konfiguracja IDE nie zostały usunięte ani przeniesione.

## Przepływ pracy

Nagrania → metadane → klatki z ROI → zatwierdzone anotacje → wersja zbioru →
trening → ocena/predykcja → wybrany eksperyment.

Kontakt i klasyfikacja jedzenia korzystają z detekcji świń i paśników.
Tracking i XAI są osobnymi odgałęzieniami; nie są wymagane do treningu.

## Wspólna logika

| Moduły w `services/` | Rola |
|---|---|
| `recordings.py`, `frames.py` | Rejestr nagrań, ekstrakcja, wznowienie i weryfikacja klatek. |
| `exports.py`, `annotations.py`, `pig_review.py` | Manifesty eksportu, kontrolowany import i ręczne decyzje o ramkach. |
| `datasets.py` | Niezmienne wersje zbiorów, podział całych nagrań, CV według kojców i kontrola sum danych. |
| `training.py` | Tryby new/resume/finetune, odtwarzanie checkpointów i ocena best.pt. Wywołania YOLO pozostają widoczne w notebookach. |
| `evaluation.py`, `xai.py` | Porównanie detekcji z etykietami i wyjaśnianie wyników. |
| `video.py` | Odczyt nagrań i obsługa modeli do predykcji/śledzenia. |
| `feeder.py`, `contact.py`, `contact_evaluation.py` | Paśniki i kontakt świnia–paśnik. |
| `eating.py`, `eating_evaluation.py` | Przypadki i klasyfikacja zachowania przy paśniku. |
| `huggingface.py` | Przyrostowa synchronizacja danych i wyników, kontrola sum i konfliktów, publikacja checkpointów. |
| `wandb_tracking.py` | Prywatny projekt W&B, historia metryk, oceny i import archiwalnych wyników. |
| `experiments.py` | Dostęp do historycznych kart, lokalnych materiałów i wyników dla panelu podziału danych. |
| `io.py`, `errors.py` | Zapis plików, sumy kontrolne, blokada treningu i błędy operacji. |

## Niezmienność danych

Podział ustawia strona `pipelines/dane/podzial_danych_treningowych.py`.
`data/metadata/datasets.json` przechowuje nazwy, wersje, nagrania i zamrożone etykiety.
`configs/split.yaml` jest historyczny i nie steruje nowymi treningami.
Każdy trening detekcji zachowuje własny `dataset/experiment.yaml` i sumy danych.
CV rotuje kojce z train + val, pozostawiając test poza rotacją.

Organizacja katalogów kodu nie zmienia klatek, wag, podziałów ani zapisanych wyników.
Historyczne karty zachowują dawne nazwy notebooków jako informację o pochodzeniu.
Pochodzenie nowego treningu jest w `model.yaml`, historia epok w `results.csv`, a końcowa walidacja i stan w `outcome.json`. Checkpointy zachowują ID runu W&B.

Instrukcje uruchamiania: [README](README.md), [pipeline’y](docs/PIPELINES.md),
[trening](docs/TRAINING.md), [dane](docs/DATA_MANAGEMENT.md).

## Cykl życia runu

`services.training.run_session` prowadzi zapis konfiguracji, stanu, czasu i metryk sesji YOLO i treningów sekwencyjnych PyTorch. Adapter `training_session` przygotowuje argumenty natywnego `model.train()`. Run ma UUID oraz grupę badawczą. W&B używa tego samego UUID także przy ponownej synchronizacji.

`services.eating.freeze_cases` wiąże zatwierdzone decyzje ze źródłową wersją detekcji. Jeden manifest `results/frozen/eating/<protokół>/vN.json` służy wielu reprezentacjom. Wersję wejścia określają również parametry obróbki oraz ewentualna lista treningowych ID. Badania sekwencyjne zapisują indeksy klatek, FPS, ramki i ID trackera w plikach NPZ. Etykieta dotyczy klatki centralnej.

`results/runs/<grupa>/<wariant>/` zawiera porównawcze treningi binarne. Dotychczasowe ścieżki detekcji, eksportów trzyklasowych oraz sekwencji nadal prowadzą do ich wyników. Zapis `evaluations/*.json` wiąże ocenę z checkpointem, sumą zbioru i parametrami. Karty w `results/experiments` pozostają dostępne dla raportów oraz historycznych porównań.
