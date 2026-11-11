# Mapa projektu

## Etapy uruchamiane w PyCharm

| Etap | Plik w `pipelines/` | Wynik |
|---|---|---|
| 00 · OneDrive | `00_connect_onedrive.py` | Jednorazowe `configure` wymaga logowania. Run montuje źródła przez rclone NFS tylko do odczytu, bez dyskowego cache filmów; `disconnect` odłącza je. Zachowuje ścieżkę `data/videos` i lokalne metadane. |
| 01 · Metadane | `01_metadata.py` | Otwiera formularz Streamlit. Przycisk „Wczytaj nowe nagrania / odśwież” wykrywa filmy w `data/videos/`. Edycja zapisuje `data/metadata/recordings.json` i kopię poprzedniej wersji w `data/backups/`. |
| 02 · Klatki i ROI | `02_extract_frames.py` | Ustaw `RECORDING_IDS` i `INTERVAL_SECONDS`. W oknie OpenCV wybierz prostokąt, wielokąt lub cały kadr. JPG, opisy klatek i manifest ekstrakcji trafiają do `data/frames/<rec_ID>/`. |
| 03 · Eksport | `03_export_ultralytics.py` | Ustaw `RECORDING_IDS` i opcjonalną nazwę paczki. Skrypt tworzy `images.zip` i lokalny manifest w `data/exports/`. Wyślij zdjęcia do ręcznej anotacji. |
| 04 · Import | `04_import_ultralytics.py` | Wskaż ręcznie sprawdzony ZIP YOLO lub NDJSON w oknie wyboru pliku na macOS. Po potwierdzeniu skrypt dopasowuje klatki do manifestu, dodaje etykiety w `labels/` i zapisuje potwierdzenia w `data/imports/`. |
| 04 · Adnotacja z modelem | `04_annotate_pigs.py` | Wybierz nagranie z ukończoną ekstrakcją i własny model. Edytor otwiera wszystkie klatki tego nagrania bez adnotacji świń, pomijając także potwierdzone zdjęcia bez świń. Enter akceptuje ramkę, D ją odrzuca, E edytuje, A dodaje, Z cofa. Strzałki przeglądają zdjęcia. S importuje zweryfikowane ramki bieżącego zdjęcia i przechodzi dalej. Pusty wynik i zastąpienie istniejących etykiet wymagają potwierdzenia. |
| 05 · Trening | `05_train_model.ipynb` | Wybierz nagrania do `train`, `val` i `test`, przygotuj dane i uruchom nowy trening lub wznów zapisany. Walidacja i końcowy test mają osobne komórki. |
| 06 · Ocena detekcji | `06_evaluate_model.ipynb` | Oceń `best.pt` na zapisanym `val` lub `test`. Obejrzyj metryki, błędy według nagrania i porównanie zatwierdzonych ramek z predykcjami na wybranej klatce. Opcjonalny EigenCAM pokazuje cechy modelu. |
| 07 · Predykcja | `07_predict_video.ipynb` | Ustaw `MODEL`, `RECORDING_ID`, `START` i `DURATION`. Notebook wywołuje `model.predict()` na klatkach nagrania, wyświetla podgląd i zapisuje MP4 w `results/predictions/`. Dostępna jest także predykcja dla zdjęcia. |
| 08 · ByteTrack | `08_bytetrack.ipynb` | Samodzielny notebook z takimi samymi ustawieniami. Wywołuje `model.track()` z `bytetrack.yaml` i zapisuje film z ID w `results/tracking/`. |

Pliki 01–04 uruchamia się przez **Run**. W notebooku 05 uruchamia się wybrane komórki. Wywołanie generatora z terminala przez `python -m pipelines.prepare_dataset NAZWA` nadal pobiera podział z `configs/split.yaml`.

## Logika w `services/`

Źródła są dostępne przez `data/videos`. Etap 00 po poprawnym podłączeniu rclone przełącza to dowiązanie na `data/cloud_videos`; odczyt jest tylko zdalny, z `--read-only --vfs-cache-mode off`. Przed aktywacją pozostaje dotychczasowy dostęp przez aplikację OneDrive. Nowe wpisy zachowują ścieżkę przez `data/videos`, a zdalna tożsamość pliku nie opiera się na zmiennych inode. `io.video_folder()` blokuje odczyt z odłączonego punktu montowania. Metadane, JPG, etykiety i wyniki pozostają lokalnie. Zmiana czasu źródła jest dopuszczana podczas ekstrakcji tylko po weryfikacji zapisanej sumy SHA-256 przy zgodnym rozmiarze; historyczne sygnatury i snapshoty pozostają bez zmian. Etap 01 rozdziela metadane kompletne i wymagające uzupełnienia; etap 02 otrzymuje postęp przez opcjonalny callback z serwisu ekstrakcji.

| Moduł | Odpowiedzialność |
|---|---|
| `recordings.py` | Wykrywanie filmów, stabilne ID i aliasy, walidacja i zapis rejestru JSON. |
| `frames.py` | Ekstrakcja, wznowienie, weryfikacja JPG i geometrii ROI. Interaktywny wybór obszaru jest w `pipelines/roi.py`. |
| `exports.py`, `annotations.py` | Eksport z manifestem, dopasowanie i przyrostowy import anotacji. Konflikty są jawne. Pusty TXT wymaga `reviewed_negative=true` w opisie klatki. |
| `pig_review.py` | Przechowuje propozycje YOLO i ręczne decyzje dla zdjęcia. Przekazuje zatwierdzony NDJSON do importera. Tożsamość lokalnej klatki potwierdzają manifest ekstrakcji i suma SHA-256. |
| `datasets.py` | Zatwierdzenia, podział całych nagrań, listy YOLO, dowiązania do JPG/TXT oraz sprawdzanie wersji danych. Blokuje wspólne ID i identyczne JPG między zbiorami. |
| `training.py` | Przygotowanie nowego treningu lub wznowienia, odczyt zapisanych metryk i ocena checkpointu. Notebook wywołuje bezpośrednio `model.train()`. |
| `evaluation.py` | Dopasowanie zapisanych predykcji do zatwierdzonych ramek przy wybranym progu pewności i rysowanie trafień, przeoczeń i fałszywych alarmów. |
| `video.py` | Lista nagrań i wag, ładowanie modelu detekcji świń, odczyt klatek z wybranego przedziału, podgląd i zapis oznaczonych klatek do MP4 przez FFmpeg. |
| `io.py`, `errors.py` | Bezpieczny zapis plików, sumy kontrolne, blokada zapisu wag i błędy operacji wsadowych. |
| `xai.py` | Istniejąca analiza XAI używana przez osobny `xai_analysis.ipynb`. |

`configs/settings.py` określa ścieżki i wymagane pola metadanych. Notebook przekazuje ręczny podział bezpośrednio do `prepare_dataset`. Każdy eksperyment zapisuje własną kopię przydziałów i skróty danych w `results/training/NAZWA/dataset/experiment.yaml`. Model bazowy i wersja Ultralytics trafiają do `model.yaml`. Ultralytics zapisuje `weights/best.pt`, `weights/last.pt`, `args.yaml` i `results.csv`.

Testy etapów 01–05 w `tests/` używają tymczasowych danych. Testy wywołań treningowych zastępują YOLO atrapą.
