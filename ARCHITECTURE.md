# Mapa projektu

## Pięć etapów uruchamianych przez użytkownika

1. `pipelines/01_metadata.py`: zwykłe Run / `python pipelines/01_metadata.py` uruchamia Streamlit tym samym interpreterem. Wykrywa nowe filmy, pokazuje braki i zapisuje metadane. Nie wykonuje ekstrakcji ani eksportu.
2. `pipelines/02_extract_frames.py`: Run, parametry na początku tego pliku → JPG + JSON każdej klatki. Wybór ID, wszystkich nagrań lub bez ukończonej ekstrakcji; opcjonalne usunięcie i odtworzenie folderu klatek nagrania. Domyślnie wybór ROI w natywnym oknie OpenCV; opcjonalnie zapisane ROI lub cały kadr. Wznowienie używa poprzedniego ROI, nadpisanie otwiera wybór ponownie. Kontrola metadanych, źródła, wznowienia i integralności jest częścią tego etapu.
3. `pipelines/03_export_ultralytics.py`: Run, parametry w tym pliku → wybrane ID, wszystkie ukończone ekstrakcje lub `pending` (bieżące ekstrakcje bez gotowej paczki). Kontrola JPG/JSON i paczka do ręcznego wysłania; nazwa własna lub automatyczna. Nie łączy się z platformą i nie uruchamia modeli.
4. `pipelines/04_import_ultralytics.py`: Run lub blok `# %%` → systemowy wybór NDJSON/YOLO ZIP na macOS i potwierdzenie ręcznej weryfikacji ramek. Import przyrostowy, bez splitów i nadpisywania; puste, błędne, jawnie niezatwierdzone i niedopasowane klatki są pomijane. Konflikty i duplikaty trafiają do terminala i raportu.
5. `pipelines/05_train_model.py`: Run lub blok `# %%` → tkinter: przypisanie całych nagrań do train/val/test, tryb, model, parametry i podsumowanie wymagające potwierdzenia. Od zera (`pretrained=False`), oficjalne/lokalne wagi i dotrenowanie tworzą nowy eksperyment. Wznowienie wskazanego przerwanego eksperymentu używa jego `last.pt` i natywnego `resume=True`, bez nowego podziału i zmiany katalogu.

## Wspólna logika — nie uruchamiać osobno

- `configs/settings.py`: ścieżki i wymagane pola metadanych.
- `configs/training.py`: domyślne epochs=100, imgsz=640, batch=8, patience=20, seed=42 oraz lista oficjalnych modeli YOLO11.
- `pipelines/metadata.py`: centralny rejestr, walidacja, braki, atomowy zapis z backupem, zachowane aliasy historyczne i walidatory ręcznych splitów.
- `pipelines/common.py`: operacje plikowe i widok zgodności historycznego API rejestru.
- `pipelines/extraction.py`: wybór nagrań i uruchamianie ekstrakcji według parametrów z pliku 02.
- `pipelines/roi.py`: wybór prostokąta lub wielokąta w OpenCV na podglądzie do 960 × 540, mapowanie do pikseli źródła i walidacja wielokąta.
- `pipelines/video.py`: wykrywanie filmów, nagłówki, zapis ROI, ekstrakcja i kontrola lokalnych klatek. Czas klatki = indeks od zera / nominalny FPS (dla VFR przybliżenie). Pig_count pochodzi z nagrania; liczba widocznych świń pozostaje null.
- `pipelines/upload.py`: wybór nagrań, historia eksportów z manifestów, kompletność, SHA256 i eksport; wykazuje grupy klatek o identycznej zawartości. Ponowna ekstrakcja lub brak paczki przywraca nagranie do `pending`.
- `pipelines/import_ultralytics.py`: NDJSON i YOLO ZIP, klasa `0: pig`, walidacja ramek, dopasowanie niezmienionych nazw do rejestru, ekstrakcji i lokalnych manifestów eksportu. Nie pobiera obrazów; nie wykorzystuje splitów z eksportu. Wspólne walidatory i bezpieczny zapis pochodzą z istniejącego importera i modułu video.
  Walidacja krawędzi dopuszcza różnice do `0.00005` wymiaru obrazu, zachowując współrzędne bez przycinania.
- `pipelines/training.py`: przywrócona odpowiedzialność dawnego modułu treningu, dostosowana do obecnych klatek. Istniejąca walidacja splitów, ekstrakcji i ramek; aprobata z raportu importu wiąże obraz i etykietę przez SHA256. Starsze raporty wymagają dostępnego, niezmienionego eksportu i jednoznacznego hasha obrazu w manifestach; ponowny import uzupełnia potwierdzenia. Sam TXT nie wystarcza. Pusty TXT jest dopuszczony tylko z jawnym `reviewed_negative: true` w JSON klatki. Brak zatwierdzonego TXT, błędna anotacja lub zmiana danych blokują trening. Ostrzeżenia dla tego samego kojca między zbiorami; identyczne JPG między zbiorami blokują start.
  Przygotowanie zachowuje rozwiązanie z dawnego `prepare_training`: dowiązania JPG i kopie etykiet. `test_model(run, checkpoint='best.pt')` jest osobnym, ręcznym wywołaniem; nigdy nie uczestniczy w wyborze najlepszego modelu podczas treningu.
- `pipelines/__init__.py`: eksport wspólnego API, bez uruchamiania procesu.

## Dane

- `data/videos/`: niezmieniane źródła.
- `data/metadata/recordings.json`: centralne metadane, stabilne ID `rec_…`; nowe pliki mają braki null.
- `data/frames/<rec_ID>/`: JPG, JSON-y i `extraction.json` z parametrami, źródłem, niezmiennym snapshotem metadanych i postępem. Wznowienie wymaga zgodności; jawne `OVERWRITE = True` usuwa cały folder danego nagrania przed ponowną ekstrakcją, po kontroli źródła i metadanych. Filmy i wcześniejsze eksporty pozostają zachowane.
- `data/frames/<rec_ID>/labels/<frame_ID>.txt`: wyłącznie niepuste, poprawne ramki YOLO potwierdzone przez użytkownika podczas importu. Zdjęcia pozostają w dotychczasowym katalogu; bez migracji i kopiowania. Obecność `labels/` blokuje nadpisanie ekstrakcji, aby chronić oznaczenia i ich powiązanie z ROI.
- `data/imports/ultralytics_<czas>.json`: osobny raport każdego importu z SHA256 źródła, potwierdzeniem weryfikacji, licznikami i szczegółami konfliktów; bez dodatkowej bazy.
- `approvals` w nowych raportach importu: identyfikator klatki oraz SHA256 obrazu i kanonicznych etykiet; tylko zaakceptowane nowe lub identyczne anotacje, bez konfliktów i predykcji.
- `data/exports/<nazwa>/images.zip`: tylko JPG do ręcznego uploadu. `manifest.json` zapisuje ID nagrań, datę i ścieżkę eksportu; wraz ze snapshotami w `metadata/` jest rejestrem gotowych eksportów. Istniejące paczki nie są nadpisywane.
- `data/backups/`: poprzednie wersje rejestru i archiwa kodu. `pipeline_cleanup_*` zawiera wycofane launchery, kod treningu i jego testy; `local_workflow_*` — wcześniejsze integracje. Stare obrazy, etykiety, eksporty JSON i baza FiftyOne pozostają zachowane, lecz nie są wymagane ani automatycznie włączane do nowych paczek.
- `splits/*.json`: zachowane ręczne konfiguracje historyczne. Etap 05 zapisuje niezmienny podział osobno we własnym eksperymencie.
- `results/training/train_NNNN/`: unikalny katalog; `config.yaml` i `dataset.yaml` (zapis JSON zgodny z YAML), `dataset_manifest.csv` z hashami, `code/` ze snapshotem bieżącego kodu i identyfikatorem Git, `dataset/images/<split>/` z dowiązaniami JPG oraz `dataset/labels/<split>/` z kopiami etykiet. Kontrola hashy źródeł i snapshotów także przed wznowieniem.
  `summary.json` przechowuje status, próby uruchomienia, czasy, najlepszą epokę wskazaną przez Ultralytics, ostatnie/najlepsze metryki z natywnego CSV oraz skróty checkpointów. `runtime_NN.json`: wersje bibliotek, architektura, rzeczywiste parametry, optymalizator, urządzenie i hash wag. Natywne `args.yaml`, `results.csv`, `weights/{best,last}.pt` i PNG pozostają w katalogu eksperymentu. Usuwane są wyłącznie wygenerowane `train_batchN.jpg` i `val_batchN_{labels,pred}.jpg` bezpośrednio w tym katalogu. Brak checkpointów każdej epoki, cache JPG i integracji loggerów.
  `.training.lock` blokuje równoległe użycie eksperymentu; martwy proces na tym samym hoście pozwala wznowić. `test/<checkpoint>_<czas>/` przechowuje oddzielną ocenę testową z hashem checkpointu; nie zastępuje walidacji.

## Zależności i weryfikacja

- `pyproject.toml`: OpenCV, Streamlit i PyYAML; pytest jako dodatek `test`, zainstalowana wersja Ultralytics jako dodatek `train`. Import modeli dopiero po potwierdzeniu treningu lub świadomym wywołaniu testu; bez FiftyOne i Label Studio. Wybór automatyczny CUDA → MPS → CPU korzysta z PyTorch.
- `tests/test_local_workflow.py`: mały sztuczny film, ekstrakcja, wznowienie, uszkodzenia, paczki i interfejs tylko do metadanych.
- `tests/test_import_ultralytics.py`: sztuczne pliki i manifesty; import częściowy i przyrostowy, konflikty, walidacja, identyfikacja i ochrona zapisanych etykiet.
- `tests/test_training.py`: sztuczne JPG, manifesty i mock YOLO; podział, pochodzenie etykiet, dataset, tryby, historia, awarie, wznowienie, ochrona snapshotu i oddzielny test. Bez trenowania ani pobierania modeli.
- `tests/test_metadata.py`, `tests/test_recordings_json.py`: zapis i backupy rejestru, zgodność ID oraz konflikty splitów.
- `README.md`: instrukcja trzech etapów przed anotacją; etapy 04–05 i ich nowe ścieżki opisano powyżej. Dawny kod treningu zachowano w backupie; aktywny jest wyłącznie moduł `pipelines/training.py`.
