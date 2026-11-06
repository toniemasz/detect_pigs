# Mapa projektu

## Etapy uruchamiane w PyCharm

| Etap | Plik w `pipelines/` | Wynik |
|---|---|---|
| 01 · Metadane | `01_metadata.py` | Otwiera formularz Streamlit. Przycisk „Wczytaj nowe nagrania / odśwież” wykrywa filmy w `data/videos/`. Edycja zapisuje `data/metadata/recordings.json` i kopię poprzedniej wersji w `data/backups/`. |
| 02 · Klatki i ROI | `02_extract_frames.py` | Ustaw `RECORDING_IDS` i `INTERVAL_SECONDS`. W oknie OpenCV wybierz prostokąt, wielokąt lub cały kadr. JPG, opisy klatek i manifest ekstrakcji trafiają do `data/frames/<rec_ID>/`. |
| 03 · Eksport | `03_export_ultralytics.py` | Ustaw `RECORDING_IDS` i opcjonalną nazwę paczki. Skrypt tworzy `images.zip` i lokalny manifest w `data/exports/`. Wyślij zdjęcia do ręcznej anotacji. |
| 04 · Import | `04_import_ultralytics.py` | Wskaż ręcznie sprawdzony ZIP YOLO lub NDJSON w oknie wyboru pliku na macOS. Po potwierdzeniu skrypt dopasowuje klatki do manifestu, dodaje etykiety w `labels/` i zapisuje potwierdzenia w `data/imports/`. |
| 05 · Trening | `05_train_model.ipynb` | W notebooku wyświetl dostępne nagrania i wpisz ich ID do list `train`, `val` i `test`. Wybierz model i parametry, przygotuj dane i uruchom trening. Wznowienie, walidacja, końcowy test i predykcja na zdjęciu lub filmie mają osobne komórki. |

Pliki 01–04 uruchamia się przez **Run**. W notebooku 05 uruchamia się wybrane komórki. Wywołanie generatora z terminala przez `python -m pipelines.prepare_dataset NAZWA` nadal pobiera podział z `configs/split.yaml`.

## Logika w `services/`

| Moduł | Odpowiedzialność |
|---|---|
| `recordings.py` | Wykrywanie filmów, stabilne ID i aliasy, walidacja i zapis rejestru JSON. |
| `frames.py` | Ekstrakcja, wznowienie, weryfikacja JPG i geometrii ROI. Interaktywny wybór obszaru jest w `pipelines/roi.py`. |
| `exports.py`, `annotations.py` | Eksport z manifestem, dopasowanie i przyrostowy import anotacji. Konflikty są jawne. Pusty TXT wymaga `reviewed_negative=true` w opisie klatki. |
| `datasets.py` | Zatwierdzenia, podział całych nagrań, listy YOLO, dowiązania do JPG/TXT oraz sprawdzanie wersji danych. Blokuje wspólne ID i identyczne JPG między zbiorami. |
| `training.py` | Przygotowanie nowego treningu lub wznowienia, odczyt zapisanych metryk i ocena checkpointu. Notebook wywołuje bezpośrednio `model.train()`. |
| `io.py`, `errors.py` | Bezpieczny zapis plików, sumy kontrolne, blokada zapisu wag i błędy operacji wsadowych. |
| `xai.py` | Istniejąca analiza XAI używana przez osobny `xai_analysis.ipynb`. |

`configs/settings.py` określa ścieżki i wymagane pola metadanych. Notebook przekazuje ręczny podział bezpośrednio do `prepare_dataset`. Każdy eksperyment zapisuje własną kopię przydziałów i skróty danych w `results/training/NAZWA/dataset/experiment.yaml`. Model bazowy i wersja Ultralytics trafiają do `model.yaml`. Ultralytics zapisuje `weights/best.pt`, `weights/last.pt`, `args.yaml` i `results.csv`.

Testy etapów 01–05 w `tests/` używają tymczasowych danych. Testy wywołań treningowych zastępują YOLO atrapą.
