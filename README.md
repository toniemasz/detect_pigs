# detect_pigs

Lokalny projekt Python do zarządzania nagraniami świń, ekstrakcji klatek,
preanotacji YOLO i synchronizacji zatwierdzonych etykiet z Label Studio.
Bez GUI. Źródła pozostają na dysku, metadane i historia w SQLite.

## Instalacja

Python 3.11 lub 3.12; środowisko należy wybrać również jako interpreter PyCharm.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
# Tylko gdy potrzebujesz inferencji rzeczywistego modelu:
python -m pip install -e '.[yolo]'
```

Na tej maszynie uruchomiono testy w Pythonie 3.11, OpenCV 4.11 i PyAV 16.1.
Lokalne `.venv` wykorzystuje istniejące pakiety systemowe; powyższe polecenia
pozwalają odtworzyć odrębne środowisko. Label Studio i jego SDK ML Backend
instaluj w osobnym środowisku, zgodnie z [instrukcją integracji](docs/LABEL_STUDIO.md).
Nie pobieramy wag automatycznie: przekaż istniejący plik modelu z klasą `pig`
lub dopasuj `classes` **przed pierwszym uruchomieniem**.

## Szybki start

1. Dostosuj `configs/settings.yaml` i skopiuj/uzupełnij
   `configs/recording.example.yaml`. Czas nagrania musi mieć offset strefy.
2. Zarejestruj istniejący plik (bez przenoszenia ani kopiowania źródła):

   ```sh
   python scripts/01_register_recording.py --source /absolute/video.mp4 --metadata configs/recording.example.yaml --dry-run
   python scripts/01_register_recording.py --source /absolute/video.mp4 --metadata configs/recording.example.yaml
   ```

3. Użyj zwróconego ID; interwał i ROI można zmienić w `configs/extraction.yaml`:

   ```sh
   python scripts/02_extract_frames.py --recording-id REC_000001
   python scripts/03_select_frames.py --recording-id REC_000001 --method interval --threshold 3
   ```

4. Opcjonalnie wykonaj preanotację (parametry w `configs/models.yaml`):

   ```sh
   python scripts/05_predict_frames.py --recording-id REC_000001 --model-path models/best.pt
   ```

5. Uruchom/skonfiguruj Label Studio, ustaw `LABEL_STUDIO_API_KEY` w środowisku,
   udostępnij katalog `data` według [LABEL_STUDIO](docs/LABEL_STUDIO.md), następnie:

   ```sh
   python scripts/04_import_label_studio.py --recording-id REC_000001
   ```

6. W Label Studio popraw i zapisz anotacje. Przejrzyj wynik, odczytaj ID anotacji
   z API zadania i jawnie zatwierdź konkretną wersję:

   ```sh
   python scripts/08_approve_annotation.py --frame-id REC_000001_F000000000 --annotation-id 123 --reviewer tomasz
   python scripts/06_sync_annotations.py
   python scripts/07_validate_dataset.py
   python scripts/10_report.py --recording-id REC_000001
   ```

7. Po walidacji przygotuj niezmienny snapshot YOLO:

   ```sh
   python scripts/09_prepare_dataset.py --output data/datasets/v1
   ```

   Podział odbywa się według nagrania. Przy małej liczbie nagrań część splitów
   pozostaje pusta; przed treningiem dodaj niezależne źródła. Trening nie jest
   wykonywany przez ten projekt.

Każdy skrypt obsługuje `--help`, `--config` i `--dry-run` (dla odczytów bez efektu).
Skrypty uruchomisz także z PyCharm po instalacji pakietu w interpreterze projektu.
Wyniki są wypisywane jako JSON, logi na stderr. Walidacja/błędy synchronizacji
zwracają niezerowy kod zakończenia.

## API Pythona

```python
from pipelines import extract_frames, get_frame_lineage, sync_annotations

frames = extract_frames("REC_000001", interval_seconds=3, roi=None)
print(get_frame_lineage(frames[0].frame_id))
report = sync_annotations()  # tylko jawnie zatwierdzone wersje
```

`python scripts/00_run_until_review.py --source /absolute/video.mp4 --metadata configs/recording.example.yaml`
wykonuje rejestrację, ekstrakcję i import, po czym zatrzymuje się na ręcznej
anotacji. `--model-path` włącza opcjonalną preanotację. Ten skrypt nie zatwierdza
ani nie synchronizuje etykiet. Alternatywnie: `python -m pipelines <akcja> ...`.

## Testy i bezpieczeństwo

```sh
python -m pytest tests/test_frames.py -q
python -m pytest -q
```

Testy tworzą własne filmy/bazy w katalogach tymczasowych i używają kontrolowanego
API oraz predyktora. Nie potrzebują Twoich nagrań, wag ani serwera. Rzeczywista
inferencja YOLO, lokalny serwer Label Studio i SDK ML wymagają osobnej weryfikacji
w środowisku użytkownika. Nie wykonano automatycznych połączeń do jego serwera.

Źródła nie są nadpisywane ani usuwane. Synchronizacja kopiuje klatki, wersjonuje
anotacje i zachowuje stare etykiety w `data/backups/labels/`. Nie zastępuje to
pełnego backupu: kopię SQLite wykonuj przez SQLite backup API przy zatrzymanych
writerach pipeline'ów i archiwizuj ją razem z danymi oraz konfiguracją.
Migracje istniejących schematów wymagają jawnej implementacji; nieznana wersja
bazy jest odrzucana. Sekrety w zmiennych środowiskowych, nie w YAML ani Git.

## Dokumentacja

- [AGENTS](AGENTS.md) — krótki kontekst i zasady pracy agentów.
- [Architektura](docs/ARCHITECTURE.md), [model danych](docs/DATA_MODEL.md).
- [Pipeline'y](docs/PIPELINES.md), [cykl życia](docs/DATA_LIFECYCLE.md).
- [Label Studio](docs/LABEL_STUDIO.md), [przykład GoPro](docs/EXAMPLES.md).
- [Decyzje](docs/DECISIONS.md).

Do rutynowego wyszukiwania używaj `rg --files` i `rg -n 'wzorzec' src/`.
`.ignore` pomija dane, wagi i obrazy (z wyjątkiem ilustracji w `docs/`),
`.gitignore` chroni lokalne artefakty i sekrety. Kod `src/models/` pozostaje widoczny.
Dane można wskazać jawnie przez `rg --no-ignore ... data/konkretny_plik.txt`.
Aby ograniczyć kontekst agentów, zlecaj konkretny wynik, wskazuj ścieżki i kryteria
akceptacji; odwołuj się do dokumentów zamiast wklejać je ponownie.
