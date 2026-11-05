# Mapa projektu

## Trzy etapy uruchamiane przez użytkownika

1. `pipelines/01_metadata.py`: zwykłe Run / `python pipelines/01_metadata.py` uruchamia Streamlit tym samym interpreterem. Wykrywa nowe filmy, pokazuje braki i zapisuje metadane. Nie wykonuje ekstrakcji ani eksportu.
2. `pipelines/02_extract_frames.py`: Run, parametry na początku tego pliku → JPG + JSON każdej klatki. Wybór ID, wszystkich nagrań lub bez ukończonej ekstrakcji; opcjonalne usunięcie i odtworzenie folderu klatek nagrania. Domyślnie wybór ROI w natywnym oknie OpenCV; opcjonalnie zapisane ROI lub cały kadr. Wznowienie używa poprzedniego ROI, nadpisanie otwiera wybór ponownie. Kontrola metadanych, źródła, wznowienia i integralności jest częścią tego etapu.
3. `pipelines/03_export_ultralytics.py`: Run, parametry w tym pliku → wybrane ID, wszystkie ukończone ekstrakcje lub `pending` (bieżące ekstrakcje bez gotowej paczki). Kontrola JPG/JSON i paczka do ręcznego wysłania; nazwa własna lub automatyczna. Nie łączy się z platformą i nie uruchamia modeli.

## Wspólna logika — nie uruchamiać osobno

- `configs/settings.py`: ścieżki i wymagane pola metadanych.
- `pipelines/metadata.py`: centralny rejestr, walidacja, braki, atomowy zapis z backupem, zachowane aliasy historyczne i walidatory ręcznych splitów.
- `pipelines/common.py`: operacje plikowe i widok zgodności historycznego API rejestru.
- `pipelines/extraction.py`: wybór nagrań i uruchamianie ekstrakcji według parametrów z pliku 02.
- `pipelines/roi.py`: wybór prostokąta lub wielokąta w OpenCV na podglądzie do 960 × 540, mapowanie do pikseli źródła i walidacja wielokąta.
- `pipelines/video.py`: wykrywanie filmów, nagłówki, zapis ROI, ekstrakcja i kontrola lokalnych klatek. Czas klatki = indeks od zera / nominalny FPS (dla VFR przybliżenie). Pig_count pochodzi z nagrania; liczba widocznych świń pozostaje null.
- `pipelines/upload.py`: wybór nagrań, historia eksportów z manifestów, kompletność, SHA256 i eksport; wykazuje grupy klatek o identycznej zawartości. Ponowna ekstrakcja lub brak paczki przywraca nagranie do `pending`.
- `pipelines/__init__.py`: eksport wspólnego API, bez uruchamiania procesu.

## Dane

- `data/videos/`: niezmieniane źródła.
- `data/metadata/recordings.json`: centralne metadane, stabilne ID `rec_…`; nowe pliki mają braki null.
- `data/frames/<rec_ID>/`: JPG, JSON-y i `extraction.json` z parametrami, źródłem, niezmiennym snapshotem metadanych i postępem. Wznowienie wymaga zgodności; jawne `OVERWRITE = True` usuwa cały folder danego nagrania przed ponowną ekstrakcją, po kontroli źródła i metadanych. Filmy i wcześniejsze eksporty pozostają zachowane.
- `data/exports/<nazwa>/images.zip`: tylko JPG do ręcznego uploadu. `manifest.json` zapisuje ID nagrań, datę i ścieżkę eksportu; wraz ze snapshotami w `metadata/` jest rejestrem gotowych eksportów. Istniejące paczki nie są nadpisywane.
- `data/backups/`: poprzednie wersje rejestru i archiwa kodu. `pipeline_cleanup_*` zawiera wycofane launchery, kod treningu i jego testy; `local_workflow_*` — wcześniejsze integracje. Stare obrazy, etykiety, eksporty JSON i baza FiftyOne pozostają zachowane, lecz nie są wymagane ani automatycznie włączane do nowych paczek.
- `splits/*.json`: zachowane ręczne konfiguracje eksperymentów; nie uczestniczą w obecnym procesie przed anotacją.

## Zależności i weryfikacja

- `pyproject.toml`: OpenCV i Streamlit; pytest jako dodatek. Aktywny kod nie używa FiftyOne, Label Studio ani biblioteki modeli.
- `tests/test_local_workflow.py`: mały sztuczny film, ekstrakcja, wznowienie, uszkodzenia, paczki i interfejs tylko do metadanych.
- `tests/test_metadata.py`, `tests/test_recordings_json.py`: zapis i backupy rejestru, zgodność ID oraz konflikty splitów.
- `README.md`: instrukcja obsługi. Import etykiet z Ultralytics i trening pozostają poza bieżącym etapem.
