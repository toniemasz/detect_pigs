# Trening YOLO i eksperymenty

W katalogu projektu zainstaluj środowisko dla Pythona 3.11–3.13. Opcjonalny dodatek `wandb` służy do publikowania metryk.

```sh
python -m pip install -e ".[train,annotate,notebook,wandb]"
```

Pełny opis sygnatur, argumentów i wartości zwracanych: [referencja API](#referencja-servicesml). Gotowe przepływy: [przykłady](#kompletne-przykłady-standardowych-przepływów). Zasady rozwoju: [AGENTS.md](../AGENTS.md).

## Zbiory i wyniki w notebooku

Importuj `list_datasets`, `load_dataset`, `new_dataset`, `enable_checkpoints`, `save_result`, `load_result`, `list_results`, `compare_results` i `show_results` z `services.ml`.

| Operacja | Wywołanie |
|---|---|
| Katalog i statystyki | `list_datasets()`, `dataset.info()` |
| Detekcja świń lub paśników | `load_dataset("jasne_v1")`, `load_dataset("jasne_v1", task="feeder")` |
| Zamrożony zbiór klasyfikacji | `load_dataset("pilot", size=224, variant="pig_only")` |
| Wejście modelu | `dataset.create_yaml()` dla detekcji, `str(dataset.directory)` dla klasyfikacji |
| Obrazy oraz odpowiadające im etykiety | `dataset.get_images("val")`, `dataset.get_labels("val")` |

```python
small = new_dataset("jasne_polowa", base="jasne_v1", train_fraction=0.5, seed=42)
manual = new_dataset("reczny_01", train=["rec_0001"], val=["rec_0013"], test=["rec_0019"])
```

Udział treningowy odnosi się do liczby całych kojców. Ich liczebności mogą się różnić. Walidacja i test zbioru bazowego zachowują wszystkie przypadki. Dla detekcji etykiety mają postać tekstów YOLO w kolejności obrazów. Dla klasyfikacji są to nazwy klas. Tabele liczą obrazy klasyfikacyjne jako pojedyncze wycinki świń.

```python
from ultralytics import YOLO
from services.ml import *

dataset = load_dataset("jasne_v1")
parameters = dict(epochs=100, imgsz=800, batch=8, seed=42)
model = YOLO("yolo26s.pt")
enable_checkpoints(model, "rozdzielczosc_800", every=5, dataset=dataset, group="resolution")
training = model.train(data=dataset.create_yaml(), **parameters)
show_results(training)
result = save_result("rozdzielczosc_800", model=model, dataset=dataset, group="resolution")
```

`result.info()` pokazuje konfigurację i pochodzenie. `result.parameters()` i `result.metrics()` zwracają słowniki. `result.plot()` pokazuje historię i zapisane wykresy. Możesz zapisać osobno pomiary, predykcje, tabelę lub pliki.

`group` jest opcjonalną nazwą pojedynczego folderu, np. `models`, `resolution`, `augmentation`, `cross_validation` lub własną nazwą ze spacjami. Nazwa musi być pojedynczym bezpiecznym segmentem ścieżki: bez `/`, `\`, `:`, `.`/`..` jako całej nazwy. Katalog powstaje automatycznie. Zadanie pochodzi z datasetu: wynik powyżej trafia do `results/training/resolution/rozdzielczosc_800/`; dla paśników prefiks to `results/feeder_detection/training/`, a dla klasyfikacji `results/eating_classification/training/`. Ta sama grupa trafia do metadanych i W&B. Pominięcie grupy zachowuje dotychczasowe ścieżki, np. `results/training/baseline/`.

```python
list_results(task="pig", group="resolution")
compare_results(task="pig", group="resolution")  # cała grupa, bez podawania nazw
```

Lista zawiera grupę, model, dataset, rozdzielczość (`imgsz`), epoki, parametry i metryki. Filtry obejmują lokalnie dostępne wyniki. Porównanie całej grupy obejmuje główne eksperymenty; osobne ewaluacje można porównywać przez ich nazwy lub pełne ścieżki. Różnice datasetów lub podziałów nadal powodują ostrzeżenie o porównywalności.

```python
result = load_result("rozdzielczosc_800", group="resolution", task="pig")
dataset = result.load_dataset()
model = result.load_model()
metrics = model.val(data=dataset.create_yaml(), split="val")
save_result("walidacja_01", parent=result, dataset=dataset, split="val", metrics=metrics)
predictions = model.predict(source=dataset.get_images("val"), conf=0.25)
save_result("predykcja_01", parent=result, dataset=dataset, split="val", predictions=predictions)
# save_result("analiza_01", table=ramka_danych, files=[sciezka_filmu])
```

Przy ocenie na osobnym zbiorze wywołaj `result.check_split(dataset, "test")`. Sprawdza nagrania i kojce widziane przez model. Do wyboru wariantu służy walidacja. Oceny dziedziczą grupę rodzica i współdzielą jego wagi. Przy powtarzających się krótkich nazwach zawęź `group` i `task` lub podaj pełną ścieżkę względem `results/`. Odczyt nie wybiera pierwszego z kilku pasujących wyników. Bez filtrów nadal można odczytywać dotychczasowe eksperymenty.

Grupę treningu ustaw przed `model.train()` przez `enable_checkpoints()`, a następnie podaj ją w `save_result()`. Zapis uzupełnia metadane w katalogu checkpointów. Próba zapisania treningu w innej grupie zgłasza błąd, aby nie kopiować wag. Helper `run_path()` kieruje nowe warianty do grupy zadania, ale zachowuje istniejące przebiegi w `runs/`; notebooki podają też poprzednie nazwy grup przez `legacy_groups`. Istniejące wyniki i datasety pozostają w swoich katalogach.

## Checkpointy i drugi komputer

`every=5` włącza wysyłkę po pierwszej epoce, co pięć epok i po ukończeniu. `every=0` wyłącza wysyłki podczas treningu. Jawny `save_result()` i zapis nowego zbioru podejmują próbę synchronizacji. Błąd połączenia jest raportowany przy zachowanym zapisie lokalnym. Zdalny zapis wymaga uprawnień do repozytorium HF.

### Przygotowanie danych i szablon pojedynczego treningu

Przed notebookami na Windows przeczytaj
[00_START_WINDOWS_NVIDIA.txt](../pipelines/treningi/00_START_WINDOWS_NVIDIA.txt).
Instrukcja obejmuje środowisko Python, instalację PyTorch CUDA według oficjalnego selektora,
kernel i logowanie HF. Notebooki treningu, oceny i strojenia mają domyślne `DEVICE=0`.
Wspólny `check_device()` korzysta z wyboru urządzenia Ultralytics, pokazuje GPU/VRAM/PyTorch/CUDA
i wykonuje małą operację GPU przed pobieraniem danych. Brak lub błąd CUDA zatrzymuje start;
CPU wymaga jawnego `DEVICE="cpu"`. Trening, strojenie i ocena mają `workers=0`.
Kod używa `pathlib`, a pliki konfiguracji eksperymentu są czytane jako UTF-8.

[00_przygotuj_dane.ipynb](../pipelines/treningi/00_przygotuj_dane.ipynb) odświeża katalog HF,
pokazuje wersje i liczności, a następnie przygotowuje wybrany zbiór przez `load_dataset(...,
task="pig", prepare_splits=("train", "val"))`, `dataset.info()` i `dataset.create_yaml()`.
Nie pobiera zdjęć testowych i nie publikuje danych. Wypisane przypisanie `DATASET = {...}`
zawiera dokładną tożsamość zbioru oraz rewizję HF.

Otwórz [01_szablon_treningu.ipynb](../pipelines/treningi/01_szablon_treningu.ipynb), wybierz jeden
wariant i wklej ten sam identyfikator do jednej komórki konfiguracji. Możesz też skopiować szablon. Notebooki
działają również z katalogu `pipelines/treningi/`. Szablon sprawdza przypiętą wersję Ultralytics,
pokazuje jej domyślne opcje detekcji i wymaga zgodności danych przed startem. Nowy run przekazuje
krótkie `RUN_NAME` i `group=GROUP` do `enable_checkpoints()` i `save_result()`; API wybiera
`training/{GROUP}/{RUN_NAME}`. Używa `every=0`, `save=True`, `save_period=-1` i `plots=True`. Wznawia
tylko poprawny lokalny `last.pt`; ukończonego runu nie trenuje ponownie. `save_result()` publikuje
końcowy wynik z `overwrite=False`, a osobna kontrola potwierdza zgodność plików na HF i pokazuje
link albo informację o wyniku potwierdzonym tylko lokalnie. Podczas tej pracy wystarcza `hf auth login`
w terminalu; notebooki nie zawierają tokenów.

`prepare_splits` określa wyłącznie części przygotowywanego wejścia. Nie zmienia `dataset.split`,
`dataset.identity`, źródłowej definicji ani wersji. Lokalny widok w istniejącym cache `inputs/train_val`
współdzieli źródłowe obrazy. Jego referencja zawiera tożsamość i wybór części, dzięki czemu wspólne API
odtwarza i sprawdza go także po restarcie kernela lub na innym komputerze. Synchronizacja takiego
widoku wyłącznie sprawdza źródłową definicję i używane obrazy na HF, bez wysyłania widoku lub testu.

### Porównanie detektorów świń

W `pipelines/treningi/` przebieg eksperymentu obejmuje cztery notebooki:

1. [00_przygotuj_dane.ipynb](../pipelines/treningi/00_przygotuj_dane.ipynb) przygotowuje jedną zamrożoną
   referencję danych i pokazuje split według nagrań. Test pozostaje zarezerwowany, także dla słabego światła.
2. [01_szablon_treningu.ipynb](../pipelines/treningi/01_szablon_treningu.ipynb) uruchamia pojedynczy wybrany
   wariant z grupy `detekcja_swin`. Konfiguracje to YOLO11n/s i YOLO26n/s przy 640 px oraz YOLO11n/YOLO26n
   przy 480 i 960 px. Domyślne ustawienia: 50 epok, seed 42, AdamW, batch 8, stała augmentacja,
   `patience=0`, bez limitu czasu. Nie ma automatycznej kolejki.
3. [02_porownanie_detektorow.ipynb](../pipelines/treningi/02_porownanie_detektorow.ipynb) ocenia jeden run
   i porównuje zapisane wyniki. mAP50–95 pochodzi z natywnej walidacji przy `conf=0.001`; confidence wybiera
   minimalne MAE liczenia na val (remis: niższy próg). Recall przy tym progu pochodzi z krzywej przy IoU 0.5.
   Pomiar czasu ma batch 1, FP32, rozgrzewkę i trzy przejścia, z kontrolą wspólnego sprzętu i protokołu.
4. [03_strojenie_detektora.ipynb](../pipelines/treningi/03_strojenie_detektora.ipynb) używa natywnego
   `model.tune(use_ray=False)`, domyślnie 20 prób po 40 epok. Dla przypiętego Ultralytics 8.4.199
   `space` zawiera krotki: `lr0=(0.0002, 0.003)`, `lrf=(0.01, 0.1)`,
   `weight_decay=(0.0001, 0.001)`. Pozostałe parametry, w tym augmentacja i AdamW, pochodzą ze zwycięzcy.

Po wyborze modelu i rozdzielczości ustaw `WINNER_RUN` w szablonie i ręcznie wybieraj `standard`, `none`,
`geometry`, `lighting`. Standard używa domyślnych transformacji przypiętej wersji, z opcjonalnymi
Albumentations; środowisko jest zapisane i sprawdzane. Identyczny ukończony standard jest ponownie używany.
`none` zeruje transformacje geometryczne, HSV, bgr, mosaic/mixup/cutmix/copy-paste i podaje
`augmentations=[]`. Geometria i oświetlenie dziedziczą tę samą wyłączoną bazę. Resize/letterbox pozostają
przygotowaniem wejścia. `augment=False` samo nie wyłącza augmentacji treningowej.

Nazewnictwo określa [AGENTS.md](../AGENTS.md#nazewnictwo-eksperymentu-porównania-detektorów-świń).
`RUN_NAME=None` wylicza `{CONFIGURATION}-{AUGMENTATION}-{VARIANT}-e{EPOCHS}-b{BATCH}-s{SEED}`,
np. `yolo11n-640-standard-baseline-e50-b8-s42`. Wariant tuned dodaje sumę pliku hiperparametrów.
`RUN_NAME` w notebooku oceny wskazuje ten trening albo jego pełną referencję.
`EVALUATION_NAME=None` wybiera `{SPLIT}-count-speed-01` dla oceny potomnej.
Identyfikatory konfiguracji i augmentacji są takie same w tabelach, nazwach i metadanych.
Istniejące wyniki, także w `results/runs/`, są odczytywane bez zmiany nazw i lokalizacji.

Tuner zapisuje lokalne natywne pliki pod `results/training/detekcja_swin/_tuning/`: historię
`tune_results.ndjson`, `best_hyperparameters.yaml` i protokół odtwarzający wybrane stałe parametry.
Izolowana konfiguracja Ultralytics wyłącza publikację i integracje także w procesach potomnych.
Próby nie używają `enable_checkpoints()` ani `save_result()` i nie są publikowane.
`TUNE_NAME=None` wylicza nazwę ze zwycięzcy i budżetu, np.
`yolo11n-640-standard-tune-adamw-i20-e40-b8-s42`. Kontrola konfiguracji pozwala też otworzyć
istniejący katalog do odczytu; tylko jawna komórka startu wymaga nowej nazwy. Ścieżka
`BEST_HYPERPARAMETERS` jest wypisywana względem repozytorium z separatorami `/`, także na Windows.

Do szablonu przenieś ścieżkę `BEST_HYPERPARAMETERS`, zachowując `WINNER_RUN` wybranej augmentacji.
Szablon sprawdza pochodzenie i zakres trzech liczb. Trening końcowy startuje przez `YOLO(MODEL)`
z oryginalnych wag o zgodnej sumie, nigdy z checkpointu próby. Uruchom ręcznie baseline i tuned dla seedów
42, 43, 44 z tym samym pełnym budżetem epok. Notebook oceny sprawdza sześć parowanych wyników i pokazuje
średnie, odchylenia standardowe i różnice w parach.

Oceny zapisuje istniejące `save_result(parent=...)`, bez kopii wag. Test wymaga jawnego zamknięcia wyboru,
progu z walidacji tego samego checkpointu i wskazania testowych nagrań przy słabym świetle.
`check_split()` zachowuje kontrolę niezależności nagrań i kojców. Wspólna logika konfiguracji jest w
`services.detector_experiments`, a pomiarów w `services.evaluation`; nie powstaje osobny system danych
ani wyników. Kontrola HF po zapisie potwierdza pliki konkretnego właściwego runu lub oceny.

### Pojedynczy detektor świń

[train_detect_pigs.ipynb](../train_detect_pigs.ipynb) trenuje jeden model pod jawnym kluczem
`runs/{GROUP}/{RUN_NAME}`. Używa `services.huggingface.refresh_dataset_catalog()` do odświeżenia
katalogu również przy obecnym cache. Funkcja zwraca rewizję HF, pobiera metadane oraz niezmienne
definicje `source.json` i `definition.json`, bez zdjęć i eksportów. Konflikt lokalnej definicji
przerywa pobieranie; zmienny katalog metadanych jest odświeżany. Wybrany dataset przygotowuje
standardowe `create_yaml()` bez zmiany jego podziału; trening i walidacja używają tylko `train` i `val`.

`services.training.inspect_training(key)` sprawdza lokalny katalog i jedną rewizję HF, bez zapisu.
Zwraca słownik `mode` (`new`, `resume`, `completed`), `path`, `local`, `remote`, `revision`.
Nowy klucz musi być pusty lokalnie i na HF. Istniejący run wymaga niepustych `best.pt`, `last.pt`,
`results.csv`, `model.yaml` i `args.yaml`. Niepełny run, konflikt plików lub błąd HF zgłasza wyjątek.
Lokalny checkpoint może wyprzedzać HF, jeśli zapisana `.hf_checkpoint.json` potwierdza niezmienioną
zdalną wersję tego runu. Kontrola stanu nie zastępuje `verify_resume_checkpoint()` ani kontroli
datasetu i parametrów podczas wznowienia. Starsze, niepełne formaty obsługuje dotychczasowe API.

Kontekst `services.huggingface.read_only_datasets()` zmienia synchronizację nazwanych zbiorów
w samą weryfikację HF. Brak lub różnice plików zbioru zgłaszają błąd; dataset nie jest publikowany.
Kontekst obejmuje preflight, callbacki treningu i `save_result()`, pozostawiając publikację wyników
istniejącym mechanizmom. Notebook nie nadpisuje kart ani nie trenuje ukończonego runu.
Przy wznowieniu wymaga identycznych ustawień, a efektywną konfigurację pokazuje z checkpointu.
Po zapisie sprawdza stan HF i zgodność plików, osobno raportując wynik dostępny tylko lokalnie.

```python
result = load_result("rozdzielczosc_800", group="resolution", task="pig")
model = result.load_model("last")
model.train(resume=True)
```

Do wznowienia potrzebny jest checkpoint ze stanem optymalizatora i numerem epoki. Przy odczycie wyników historycznych dostępne informacje zależą od zachowanych plików. Historyczny eksport bez manifestu źródłowego wymaga dostępu do jego oryginalnego katalogu.

## Prywatny projekt Weights & Biases

W lokalnym pliku `.env` w katalogu projektu albo w środowisku procesu notebooka ustaw `WANDB_ENTITY` na właściciela projektu i `WANDB_API_KEY` na jego klucz. W Colabie możesz pobrać klucz z Secrets. Integracja używa hostowanego W&B i projektu `detect_pigs`. Przy pierwszym połączeniu sprawdza widoczność projektu lub żąda utworzenia prywatnego projektu. Błąd połączenia lub brak potwierdzenia prywatności pozostawia metryki lokalnie.

Grupa opisuje pytanie badawcze, np. `eating_context` albo `detection_learning_curve`. Pole `task` opisuje zadanie: `pig`, `feeder` lub `eating`. Model startowy, SHA wag, Git commit, wersja i sumy zbioru oraz parametry trafiają do konfiguracji. `hf_catalog_revision` wskazuje rewizję zweryfikowaną względem lokalnego katalogu danych. Może być pusta dla lokalnej kopii o niepotwierdzonym pochodzeniu. Po udanej publikacji checkpointu w podsumowaniu pojawia się link do wyników na HF.

| Wynik | Znaczenie |
|---|---|
| Historia epok | Liczbowe kolumny YOLO z `results.csv`, z numerem epoki jako krokiem W&B. |
| `last_epoch/*` | Ostatni zapisany wiersz historii. |
| `best/val/*` | Metryki końcowej walidacji `best.pt`. |
| `evaluation/*` | Odrębna ocena na wskazanej wersji danych i części val lub test. |
| `status`, `training_seconds`, `device`, `hardware` | Stan lokalnej sesji, łączny zarejestrowany czas i użyte urządzenie. |

`WANDB_MODE=offline` lub `disabled` pozostawia dane do późniejszej publikacji w zwykłych plikach YOLO. Taki sam przebieg działa bez instalacji W&B. Po przywróceniu trybu `online` i konfiguracji konta zsynchronizuj konkretny katalog. Import korzysta z następnego kroku istniejącego runu, więc można go ponowić.

```sh
python -m services.wandb_tracking results/training/detekcja_jasne_01
```

Polecenie przyjmuje również plik historycznej karty `results/experiments/.../result/experiment.json`. Dla archiwalnego treningu warto wskazać jego oryginalny katalog z `results.csv`, aby zaimportować wszystkie dostępne epoki. Historyczne wyniki mają deterministyczny ID oparty na ścieżce względem `results/`. Import zostawia oryginalne pliki na miejscu. W notebooku 13 można też obejrzeć stare karty, ich wersje, porównania i lokalne materiały z predykcji. Panel zbiorów pokazuje karty oraz lokalne wyniki nowych treningów.

Do W&B trafiają metryki i konfiguracja. Callback Ultralytics publikujący obrazy i wagi zostaje wyłączony dla prowadzonego treningu. Ten przepływ notebookowy obsługuje jeden proces treningowy i jedno urządzenie.

Dokumentacja dostawcy opisuje konfigurację runów i wznawianie; warunki planów sprawdź u dostawcy. [W&B SDK](https://docs.wandb.ai/models/ref/python/functions/init) · [Wznawianie runów](https://docs.wandb.ai/models/runs/resuming) · [Cennik](https://wandb.ai/site/pricing)

## Nowy eksperyment klasyfikacji

1. Otwórz `pipelines/kontakt_i_jedzenie/otoczenie.ipynb`. Na początku ustaw np. `MODEL = 'yolo26n-cls.pt'`, `MARGINS = [0, 0.25, 0.5, 1.0]`, `EPOCHS = 60` i `IMGSZ = 224`. Ustaw `HF_EVERY = 5`, jeśli checkpointy mają trafiać na HF.
2. `load_dataset("pilot")` wybiera zapisany protokół z katalogu zamrożonych przypadków. Aby zebrać nową wersję badań pod osobną nazwą, użyj `new_dataset("pilot_nowy", task="eating", base="jasne_v1", review=REVIEW, validation_recording="rec_0002")`. Parametr `validation_recording` przenosi cały kojec do walidacji.
3. Dla każdej reprezentacji podaj rozmiar i wariant w `load_dataset`, np. `size=224, variant="margin_0.25", mark_target=True`. Funkcja `prepare_input` w usłudze klasyfikacji obsługuje wspólny cache. Warianty mają osobne katalogi, konfiguracje i UUID.
4. Metryki binarne odnoszą się do klas `not_eating`, `eating`. Eksport trzyklasowy udostępnia foldery `eating`, `not_eating`, `unknown`. Notebooki badawcze konfigurują osobne oceny i wybór progów; wspólną logikę ocen utrzymuj w usługach, a wyniki zapisuj przez `save_result()`.

Na drugim komputerze podaj względną ścieżkę runu z HF, np. skopiowaną z katalogu wyników. Przywracanie wymaga przerwanego checkpointu.

```python
from configs.settings import ROOT
from services.training import restore_training

run = ROOT / 'results' / run_relative_path
restore_training(run)
```

Dla nowej reprezentacji klasyfikacyjnej funkcja pobiera manifest i brakujące dostępne klatki, odtwarza wejście, a następnie sprawdza jego sumę. Uruchom notebook z tą samą wersją i konfiguracją. Dla sekwencji potrzebne są także oryginalne filmy, ekstrakcje i detektor o zapisanej sumie. Uruchom przygotowanie sekwencji, a następnie trening z tym samym trybem ResNet. Brak źródła lub inna suma uniemożliwia potwierdzenie zgodności. Dostępność wskazanych plików na HF sprawdza odczyt `hf.verify_remote_sources(paths, ROOT / 'data')`.

Aby dosłać ukończony lokalnie run, wywołaj `hf.upload_checkpoint(run, run_relative_path, completed=True)` i sprawdź podgląd. Do zapisu użyj `dry_run=False` oraz `expected_revision` z podglądu. Znacznik zakończenia chroni checkpoint. Późniejsze, niezależne oceny można dosłać przez `hf.upload_results`. Metryki W&B można ponownie wysłać poleceniem `python -m services.wandb_tracking ŚCIEŻKA_RUNU`.

Ponowny zapis istniejącego wyniku wymaga jawnego `save_result(..., overwrite=True)`. Domyślne `overwrite=False` zgłasza `FileExistsError`. Jawne nadpisanie zastępuje lokalny zapis i pozwala aktualizować jego pliki na Hugging Face. Poprzedni lokalny katalog analizy zostaje zachowany jako ukryta kopia. Błąd synchronizacji pozostawia nowy zapis lokalnie.

Zarządzanie wynikami i odczyt historycznych kart znajdują się w `services/ml.py`. Funkcje pomocnicze używane przez Streamlit i starsze raporty są dostępne z tego samego modułu.

## Wspólne przygotowanie danych

```python
from services.ml import load_dataset, prepare_dataset, load_result

train = load_dataset("jasne_v1")
data = prepare_dataset(train)
# model.train(data=str(data), **PARAMETERS)

evaluation = load_dataset("ciemne_test_v1")
result = load_result("nazwa_treningu")
result.check_split(evaluation, "test")
model = result.load_model()
# metrics = model.val(data=str(prepare_dataset(evaluation)), split="test")
```

Wybór zbioru opiera się na nazwie. API zachowuje odczyt dawnych numerowanych wersji potrzebny do otwierania historycznych wyników. Każdy nowy zapis tworzy odrębną nazwę. Przy przeniesieniu runu pobierane jest wskazane przygotowane wejście, a nie aktualny stan anotacji.

W notebookach treningowych `plots=True` włącza natywne wykresy strat i metryk, rozkład etykiet, krzywe PR/F1, macierze pomyłek i podglądy batchy. Przy wznowieniu można zmienić samą opcję `plots`. Dla ukończonego treningu historię odtwarza `ultralytics.utils.plotting.plot_results`, a diagnostykę `best.pt` ponowna walidacja z `plots=True`. Historyczne batchy z augmentacją wymagają zapisanych obrazów z czasu treningu.

## Zasady dalszego rozwoju

Obowiązujące instrukcje dla całego repozytorium znajdują się w [AGENTS.md](../AGENTS.md). Przed dodaniem funkcjonalności sprawdź istniejące metody. Rozszerzaj wspólną bibliotekę, jeżeli brakuje możliwości potrzebnej w kilku miejscach. Notebook zachowuje rolę konfiguracji i sekwencji: dane → trening → prezentacja → zapis. Korzystaj z głównego API `services.ml`; nie twórz osobnych rejestrów wyników, callbacków synchronizacji, kopii wag i datasetów ani powielonych helperów.

## Referencja services.ml

Poniższy opis odpowiada lokalnej implementacji. `*` w sygnaturze oznacza argumenty przekazywane po nazwie. `Path` oznacza `pathlib.Path`, a `DataFrame` — `pandas.DataFrame`. Metody wyświetlające tabele również je zwracają, poza `show_results()`. Import `from services.ml import *` obejmuje `Dataset`, `Result` i dziesięć funkcji głównego API opisanych poniżej. Funkcje dodatkowe wymagają jawnego importu. Nazwy zaczynające się od `_` są szczegółami implementacji, nie interfejsem notebooków.

### load_dataset

```python
load_dataset(name, *, task=None, version=None, identity=None, prepare_splits=None, **representation)
```

- `name`: nazwa istniejącego zbioru lub dozwolona względna nazwa wewnątrz katalogu danych. Obsługuje aliasy i historyczny fallback z `name` do `name_v1` przy odczycie bez jawnej wersji.
- `task`: `None` pozostawia rozpoznanie istniejącym metadanym; `pig` lub `feeder` wybiera widok detekcji; `eating` wskazuje klasyfikację. Dla detekcji domyślną wartością w braku metadanych jest `pig`.
- `version`: dokładny zapisany numer wersji zbioru detekcji. Brak wskazanej wersji zgłasza błąd; API nie zastępuje jej najnowszą. Dawne wersje są odczytywane z katalogu historycznego. Dla niezmiennej nazwy bez numeru pozostaw `None` i przekaż `identity`.
- `identity`: oczekiwany pełny słownik `dataset.identity`. Inna nazwa, wersja, przynależność do części albo suma obrazów lub etykiet zatrzymuje odczyt przed pobraniem zdjęć. Wznowienie przez `Result.load_dataset()` nadal odtwarza referencję zapisanego modelu.
- `prepare_splits`: opcjonalna lista części detekcji, np. `("train", "val")`, pobieranych i przygotowywanych przez `create_yaml()`/`prepare_dataset()`. Pełna tożsamość i zapisany podział pozostają bez zmian. Domyślne `None` zachowuje dotychczasowe przygotowanie wszystkich części. Referencje ograniczonego wejścia można odtwarzać bez publikacji kolejnego datasetu.
- `representation`: opcje reprezentacji zamrożonych przypadków klasyfikacji: `size=224`, `variant='pig_only'`, `mark_target=False`, `classes='binary'`, `train_ids=None`, `previous=None`. `variant` może wskazywać m.in. `pig_only`, `full_feeder` lub `margin_0.25`; zakres zależy od protokołu. `classes` przyjmuje `'binary'` lub `'three_class'`, `train_ids` ogranicza identyfikatory przypadków treningowych, a `previous` jest ścieżką wcześniejszego eksportu z `manifest.json`, z którego usługa może ponownie wykorzystać wycinki po sprawdzeniu zgodności przypadków i sum kontrolnych. Historyczny `ExportedEatingDataset` przyjmuje tylko `variant`, więc nie przekazuj mu pozostałych opcji. Detekcja nie przyjmuje opcji reprezentacji.

Zwraca `Dataset` dla detekcji, `EatingDataset` dla zamrożonego protokołu lub `ExportedEatingDataset` dla istniejącego eksportu. W razie braku plików może pobrać nazwany zbiór/protokół z HF. Samo otwarcie reprezentacji nie jest treningiem; wejście klasyfikatora jest przygotowywane przy dostępie do `directory`/`identity`. Nie tworzy nowej nazwy zbioru.

### new_dataset

```python
new_dataset(name, *, train=None, val=None, test=None, base=None,
            train_fraction=1, seed=42, task=None, review=None,
            validation_recording=None, **representation)
```

| Argument | Znaczenie |
|---|---|
| `name` | Nowa, nieużywana nazwa bez ścieżki. Kolizja zgłasza `FileExistsError`. |
| `train`, `val`, `test` | Listy identyfikatorów nagrań w podziale bez bazy. Dla detekcyjnego `base` nie wolno podawać tych list: walidacja i test są dziedziczone, a trening wybiera `train_fraction`. |
| `base` | Obiekt zbioru albo nazwa wczytywana przez `load_dataset()`. |
| `train_fraction` | Udział treningowy z zakresu `(0, 1]`, losowany według całych kojców; nie oznacza dokładnego procentu zdjęć. |
| `seed` | Ziarno powtarzalnego wyboru treningowego. |
| `task` | Zadanie nowego zbioru; detekcja `pig`/`feeder` lub protokół `eating`. |
| `review` | Katalog zatwierdzonych przypadków do zamrożenia klasyfikacji na bazie obiektu detekcji. |
| `validation_recording` | Nagranie wskazujące kojec przenoszony do walidacji przy zamrażaniu przypadków. Dotyczy klasyfikacji. |
| `representation` | Opcje `EatingDataset` opisane przy `load_dataset()`. |

Zwraca `Dataset` lub `EatingDataset` i podejmuje synchronizację nowej definicji z HF. Obsługiwane ścieżki: nazwany zbiór detekcji; protokół klasyfikacji z `base=Dataset` i `review`; podzbiór istniejącego `EatingDataset` (bez historycznego eksportu). Przy `review` podział pochodzi z bazy: nie można jednocześnie podać własnych `train`/`val`/`test` ani `train_fraction != 1`. Opcje reprezentacji i `validation_recording` nie dotyczą detekcji. Błąd synchronizacji nowego zbioru jest ostrzeżeniem przy zachowanym zapisie lokalnym; błędy walidacji nie są ignorowane.

### list_datasets i prepare_dataset

```python
list_datasets()
prepare_dataset(dataset, *, task=None, name=None, **representation)
```

`list_datasets()` nie przyjmuje argumentów. Wyświetla i zwraca `DataFrame` ze znanymi lokalnie zbiorami, wersjami (`None` dla nazwanych zbiorów bez numeru wersji), zadaniami, liczbami nagrań, obrazów i obiektów oraz obrazami w poszczególnych częściach. Odczyt statystyk klasyfikacji może przygotować reprezentację.

`prepare_dataset()` przyjmuje obiekt zbioru albo jego nazwę. Dla nazwy przekazuje `task` i `representation` do `load_dataset()`. `name` jest wyłącznie kontrolą zgodności z `dataset.name`, nie sposobem zmiany nazwy. Zwraca `Path` YAML dla detekcji lub katalogu dla klasyfikacji. Korzysta ze wspólnego przygotowania wejścia, zapisuje potrzebną definicję i sprawdza jego niezmienność przez mechanizm `seal_dataset`. Ponowne użycie tego samego wejścia nie wymaga prywatnego eksportu w katalogu runu.

### enable_checkpoints

```python
enable_checkpoints(model, name, every=5, *, dataset=None, group=None)
```

- `model`: istniejący model Ultralytics YOLO. Funkcja zastępuje jego `train` wrapperem i zwraca **ten sam obiekt**. Powtórne skonfigurowanie owiniętego modelu zgłasza `ValueError`.
- `name`: krótka nazwa runu lub obsługiwana ścieżka względem `results/`. Dla nowego eksperymentu preferuj krótką nazwę i `group`.
- `every`: nieujemny `int`, domyślnie `5`. Wysyłka checkpointów następuje po pierwszej epoce, co `every` epok oraz na końcu. `0` wyłącza wysyłkę w trakcie treningu; lokalny zapis i jawne `save_result()` pozostają dostępne.
- `dataset`: obiekt zbioru. Przy `None` dane muszą być rozpoznawalnym, przygotowanym wejściem podanym w `model.train(data=...)` lub nadpisaniach modelu.
- `group`: nazwa folderu i grupy nowego runu W&B. `None` zachowuje dotychczasową lokalizację i domyślne zachowanie śledzenia.

Właściwe przygotowanie danych, otwarcie sesji i callbacków odbywa się przy `model.train()`. Wrapper sprawdza zgodność `data`, `project`, `name` i `save_dir` z wybranym runem, prowadzi cykl życia treningu, przywraca wcześniejsze callbacki po wywołaniu i zachowuje kontrolę wznowienia. Nowy trening z istniejących wag w folderze `weights/` jest rozpoznawany jako fine-tuning. Rodzaj zadania pochodzi z datasetu. Nie wybieraj zadania nazwą grupy.

### save_result

```python
save_result(name, *, model=None, dataset=None, metrics=None, predictions=None,
            table=None, files=(), parameters=None, split=None, parent=None,
            kind=None, metadata=None, stage=None, overwrite=False,
            group=None, **card_options)
```

| Argument | Znaczenie w standardowym zapisie |
|---|---|
| `name` | Nazwa wyniku lub obsługiwana ścieżka względem `results/`. Nazwa oceny potomnej nie może zawierać ścieżki. |
| `model` | Model po treningu dla wyniku treningowego; także źródło referencji do rodzica przy ocenie/predykcji. |
| `dataset` | Dataset użyty w operacji. Jego tożsamość i referencja trafiają do wyniku; dane treningowe muszą zgadzać się z danymi trenera. |
| `metrics` | Słownik metryk lub obiekt z `results_dict`; jego obrazy/tabele z `save_dir` mogą zostać dołączone automatycznie. |
| `predictions` | Pojedynczy wynik predykcji Ultralytics lub iterowalny zbiór takich wyników. Zapisuje obrazy podglądu i `predictions.json`. |
| `table` | Obiekt z `to_csv`, zwykle `DataFrame`; zapisywany jako `table.csv`. |
| `files` | Ścieżka albo kolekcja ścieżek do plików artefaktów; trafiają do `artifacts/` z sumami kontrolnymi. Dowiązania i kolizje nazw są odrzucane. |
| `parameters` | Słownik parametrów. Przy treningu domyślnie argumenty z `args.yaml`; przy analizie domyślnie pusty słownik. |
| `split` | Oceniana część, zwykle `val` lub `test`; sama etykieta nie wykonuje kontroli wycieku danych. |
| `parent` | `Result` lub nazwa wyniku rodzica; wynik trafia do `parent.path/evaluations/name/`. Grupa jest dziedziczona; jawna grupa musi być zgodna. |
| `kind` | Jawny typ wyniku. Domyślnie rozpoznawany jako `training`, `evaluation`, `prediction` lub `analysis` z przekazanych obiektów. |
| `metadata` | Dodatkowe metadane serializowalne do JSON w standardowym `result.json`. |
| `stage` | Opcjonalny katalog plików do starszego, wersjonowanego zapisu kart; patrz poniżej. |
| `overwrite` | Domyślnie `False`: istniejący wynik powoduje `FileExistsError`. `True` świadomie zastępuje zapis lokalny i zezwala na aktualizację HF. |
| `group` | Grupa zapisu/odczytu. Przy już wskazanym katalogu treningu może zostać odtworzona z jego metadanych. |
| `card_options` | Dodatkowe argumenty wyłącznie dla trybu `stage`; w standardowym trybie nieznane opcje powodują `TypeError`. |

Zwraca `Result`. Dla natywnego treningu zapisuje kartę `result.json` i referencję datasetu w katalogu trenera, bez kopii wag. Do tego katalogu nie można dopisywać przez ten sam zapis `table`, `files` ani `predictions`; utwórz osobny wynik potomny. Próba zapisu treningu do innej jawnej grupy jest odrzucana. Istnieje historyczna ścieżka kopiowania treningu spoza docelowego katalogu bez jawnej grupy; nowych notebooków nie opieraj na niej — skonfiguruj docelowe miejsce przed treningiem.

Karta obejmuje m.in. nazwę, grupę, typ, datę, dane, parametry, metryki, urządzenie, czas treningu, rodzica i sumę jego `best.pt`. Oceny odwołują się do wag rodzica zamiast je kopiować. Zapis podejmuje publikację na HF; kolizja `FileExistsError` jest propagowana, pozostałe błędy synchronizacji są ostrzeżeniem przy zachowanym wyniku lokalnym. Zastąpienie samodzielnego katalogu zachowuje wcześniejszy katalog jako ukryte archiwum.

Przy `stage` funkcja deleguje do `save_experiment()` w trybie `create` lub `overwrite`. Wymagane dodatkowo `keep` i `notebook` podaj w `card_options`; obsługiwane są też `note`, `models`, `feeder_source`, `data`, `references`, `historical`, `original_date`. W tej gałęzi używane są `name`, `kind`, `parameters`, `metrics`, `group`, `overwrite` i opcje karty; standardowe `model`, `dataset`, `metadata`, `files`, `table`, `predictions`, `split` i `parent` nie są przetwarzane. Wynik trafia do wersjonowanego rejestru `experiments/`, a następnie jest synchronizowany przez wrapper. Nowe treningi zapisuj standardową ścieżką.

### load_result, list_results, compare_results i show_results

```python
load_result(name, *, group=None, task=None)
list_results(*, task=None, group=None)
compare_results(names=None, *, task=None, group=None)
show_results(result)
```

- `load_result`: `name` jest krótką nazwą lub pełną ścieżką względem `results/`. `group` i `task` zawężają wyszukiwanie. Zwraca jeden `Result`; wiele trafień powoduje `ValueError` z prośbą o doprecyzowanie. Najpierw szuka lokalnie, potem na HF; może pobrać pliki wyniku. Uwzględnia aktywne wersje lokalnych kart historycznych. Jawna ścieżka nie omija kontroli podanych filtrów.
- `list_results`: wszystkie argumenty są opcjonalnymi filtrami. Wyświetla i zwraca `DataFrame` z wynikami lokalnymi: `name`, `group`, `kind`, `task`, `model`, `dataset`, `epochs`, `imgsz`, `status`, `date`, `parameters`, `path`, `split`, wersją i sygnaturą danych oraz kolumnami metryk. Kolizja nazwy metryki z polem opisu dostaje prefiks `metric/`. Brak wyników daje pustą tabelę. Nie pobiera całego katalogu HF.
- `compare_results`: `names` może być nazwą, wzorcem glob (`*`, `?`, `[...]`) albo kolekcją nazw/wzorców. `None` wybiera lokalne główne wyniki w zakresie `group`/`task`, bez kart mających `parent`; bez filtrów obejmie wszystkie główne wyniki. Pusta lista oznacza pusty wybór. Krótkie nazwy bez wzorców muszą być jednoznaczne; dokładny brakujący wynik może być pobrany przez `load_result`, lecz wzorce dopasowują tylko lokalne pliki. Zwraca i wyświetla `DataFrame` z parametrami i podsumowaniami. Jeśli dostępne są historie, wyświetla je dodatkowo i zapisuje ich reprezentację `orient='split'` w `frame.attrs['history']`. Różne lub nieznane sygnatury danych, klasy, przypadki treningowe lub zadania powodują ostrzeżenie, a nie automatyczne uznanie porównania za miarodajne.
- `show_results`: przyjmuje `Result` (informacje i wykresy), obiekt metryk z `results_dict`, pojedynczą predykcję Ultralytics lub listę/tuplę predykcji (do pięciu podglądów); pozostałe obiekty przekazuje do `display`. Zwraca `None`. Generator predykcji nie ma specjalnej obsługi podglądu listy — można wybrać z niego kilka elementów przed prezentacją.

`task` filtrów wyników przyjmuje `pig`, `feeder`, `eating` lub `None`. `group=None` oznacza brak filtrowania grup, a nie wybór wyłącznie wyników bez grupy. Grupę rozpoznaje karta, konfiguracja checkpointów, rodzic lub historyczne metadane/ścieżka. Istniejące W&B `group` nie zawsze odpowiada grupie katalogu; wznowienie zachowuje zapisane śledzenie.

### Obiekty danych

`Dataset(item, task=None, split=None, train_images=None)` jest re-eksportem z `services.datasets`. `item` to zapisany snapshot katalogu, `task` wybiera widok detekcji, `split` mapuje części na nagrania, `train_images` ogranicza nazwy klatek treningowych. Zwykle używaj `load_dataset()`, zamiast budować `item` ręcznie.

| Element `Dataset` | Wynik / znaczenie |
|---|---|
| `name`, `version`, `task`, `split`, `train_images`, `identity`, `prepare_splits` | Nazwa, historyczna wersja, zadanie, pełny podział, wybór klatek, tożsamość z sumami danych i opcjonalne ograniczenie przygotowywanych części. |
| `snapshot` | Głęboka kopia słownika definicji; jej edycja nie zmienia zapisanego zbioru. |
| `get_names(split)` | Lista nazw plików dla `train`, `val` lub `test`. |
| `get_images(split)` | Lista `Path` obrazów w kolejności etykiet; pobiera brakujące pliki i sprawdza sumy. |
| `get_labels(split)` | Lista tekstów etykiet YOLO w tej samej kolejności. |
| `statistics()` | `DataFrame` ze statystykami podziałów i `total`. |
| `info()` | Wyświetla i zwraca te statystyki. |
| `folds()` | Słownik numerów foldów do widoków `Dataset`, zgodnie z usługą podziałów CV. |
| `subset(*, split=None, train_images=None)` | Nowy widok tego snapshotu z podziałem/wyborem klatek; nie zapisuje nowej nazwy. |
| `create_yaml()` | Przygotowuje/weryfikuje wspólne wejście detekcji i zwraca `Path` YAML. |

`EatingDataset(manifest, *, size=224, variant='pig_only', mark_target=False, classes='binary', train_ids=None, previous=None)` używa zamrożonego manifestu i reprezentacji opisanych przy `load_dataset()`. Udostępnia `name`, `version`, `task='eating'`, `options`, `manifest`, tabelę `cases`, `directory` (`Path` przygotowanego wejścia) i `identity` (słownik tożsamości). `get_images(split)` zwraca ścieżki wycinków, `get_labels(split)` etykiety klas, a `statistics()` i `info()` tabele analogiczne do detekcji. Nie zakładaj dostępności detekcyjnych `create_yaml()`, `folds()` ani `subset()`; nowy nazwany podzbiór twórz przez `new_dataset(base=...)`.

`ExportedEatingDataset(path, variant=None)` otwiera istniejący manifest eksportu, wybiera wariant i weryfikuje wejście. Zachowuje wspólny interfejs `directory`, `identity`, `get_images`, `get_labels`, `statistics`, `info`. Nie jest konfigurowalnym odpowiednikiem świeżego `EatingDataset`. Obie klasy są dostępne przez jawny import z `services.ml`, lecz nie należą do jego `__all__`.

### Result

`Result(path)` jest lokalnym czytnikiem katalogu, bez wyszukiwania po nazwie ani automatycznego pobrania w konstruktorze. Preferuj `load_result()`. Dla metod podsumowania katalog powinien znajdować się pod projektowym `results/`.

| Element / metoda | Argumenty i zwracana wartość |
|---|---|
| `path`, `name` | `Path` katalogu i nazwa karty lub katalogu. |
| `card`, `config` | Słowniki z `result.json`/`experiment.json` i `model.yaml`; brak pliku daje pusty słownik. |
| `identity`, `group`, `task` | Odczytana tożsamość datasetu, grupa (`str`/`None`) i zadanie; wykorzystują dostępne metadane i historyczne fallbacki. |
| `parameters()` | Słownik parametrów z karty, konfiguracji lub `args.yaml`. |
| `history()` | `DataFrame` z `results.csv`, pusty przy braku historii. |
| `metrics()` | Metryki z karty, `best/val` w `outcome.json`, plików metryk lub historii. Dla historycznych tabel może zwrócić `{'table': [rekordy]}`; przy braku danych `{}`. |
| `summary()` | Słownik jednego wiersza `list_results()` z metrykami; epoki to liczba wierszy historii albo parametr `epochs`, nie gwarantowana liczba epok planowanych. |
| `info()` | Wyświetla szczegóły, dane i parametry; zwraca jednokolumnowy `DataFrame`. |
| `load_dataset()` | Zwraca dataset odtworzony z zapisanej referencji/tożsamości, weryfikuje sumy i może pobrać brakujące dane. Nie zastępuje go najnowszym zbiorem o podobnej nazwie. |
| `check_split(dataset, split)` | Kontrola detekcji: porównuje nagrania/kojce datasetu dla `val`/`test` z historią modelu. Zwraca `None` lub zgłasza błąd; korzysta z detekcyjnego `_item`, nie jest ogólną metodą dla `EatingDataset`. |
| `load_model(checkpoint='best')` | Zwraca model YOLO z `best.pt` lub `last.pt`; inne wartości powodują `ValueError`. W razie potrzeby pobiera wagi lub rozwiązuje referencję rodzica, kontrolując zapisaną sumę `best.pt`. |
| `plot()` | Wyświetla historię, zapisane obrazy, tabele i obsługiwane media w `artifacts/`; zwraca `None`. |

Dla przerwanego treningu `load_model('last')` odtwarza dataset i automatycznie konfiguruje checkpointy. Przy ukończonym treningu, braku optymalizatora lub prawidłowej epoki zwracany model blokuje `resume=True`. `load_model()` nie wczytuje sekwencyjnego checkpointu PyTorch ResNet18; ten format obsługuje `sequence_comparison.ipynb`.

### Funkcje dodatkowe i historyczne

Importuj je jawnie. Nie zastępują standardowego przepływu nowych notebooków.

| Sygnatura | Argumenty, wynik i zastosowanie |
|---|---|
| `run_path(group, name, source, parameters, identity, *, legacy_groups=())` | Zwraca stabilny `Path` wariantu z hashem źródła, parametrów (bez `device`) i tożsamości datasetu, a dla jawnych wag także ich sumy. `name` dopuszcza litery/cyfry Unicode, `_`, `.` i `-`. `legacy_groups` to kolekcja wcześniejszych nazw grup do odczytu `runs/`; istniejący starszy przebieg pozostaje na miejscu. Kilka katalogów wariantu powoduje błąd. Nie tworzy katalogu ani modelu. |
| `experiment_index(*, group=None)` | Słownik indeksu kart wersjonowanych z `experiments[/group]/index.json`, `{}` przy braku indeksu. |
| `experiment_path(name, version=None, *, group=None)` | Zwraca `Path` aktywnej lub wskazanej numerem wersji karty w indeksie. Nie wyszukuje runów treningowych. |
| `add_note(name, text, version=None, *, group=None)` | Dopisuje niepustą notatkę do wskazanej/aktywnej wersji indeksu; zwraca `None`. |
| `restore_version(name, version, *, confirmed=False, group=None)` | Ustawia aktywną wersję w indeksie; bez `confirmed=True` wymaga potwierdzenia interaktywnego. Zwraca `None`, nie przenosi oryginalnych modeli. |
| `historical_results()` | Słownik `{Path: typ}` odkryty według znanych historycznych wzorców katalogów; tylko odczyt. Nie jest pełnym zamiennikiem rekursywnego listowania nowych grup. |
| `import_historical(path, name, *, keep=('metrics',), note='')` | Rejestruje rozpoznany historyczny wynik pod nową nazwą i zwraca `Path` karty. Kopiuje wybrane artefakty, modele wskazuje ścieżkami i sumami; oryginał zostaje na miejscu. |
| `comparison(names)` | Starsze porównanie nazw kart bez filtra grupy: zwraca słownik metryk/opisów; wymaga co najmniej dwóch zgodnych wyników i zgłasza błąd przy niezgodności. Dla nowych porównań stosuj `compare_results()`. |
| `dataset_experiments(dataset_name, dataset_version=None)` | Lista słowników wyników wersjonowanego rejestru bez grupy i treningów ze znanych historycznych wzorców. Filtruje nazwę i opcjonalnie wersję datasetu; nie pokrywa wszystkich nowych grup. |
| `detection_data(run, part=None)` | Dla `Path` runu i opcjonalnego podziału zwraca słownik historycznej tożsamości detekcji, podziałów, liczebności i sygnatur. Przy braku snapshotu dane są ograniczone. |
| `recording_data(ids, photos=())` | Dla identyfikatorów nagrań i opcjonalnych ścieżek zdjęć zwraca słownik `{id: {'pen': ...}}`; może uzupełnić identyfikatory z projektowych klatek. |
| `compare_evaluations(paths)` | Czyta historyczne raporty JSON i zwraca `{ścieżka: metrics}`; ostrzega przy różnych lub niepełnych protokołach. Nie przyjmuje obiektów `Result` zamiast ścieżek JSON. |
| `annotation_classifiers()` | Lista słowników `run`, `name`, `representation` dla ukończonych, rozpoznanych historycznych klasyfikatorów binarnych z wagami. |
| `classifier_evaluations(run, checkpoint_sha256)` | Lista słowników `split`, `accuracy`, `source` z raportów JSON zgodnych z sumą checkpointu, z fallbackiem walidacji do historycznego `best/val`. `run` to `Path`. |

Pełny kontrakt starszego zapisu kart:

```python
save_experiment(stage, *, mode, name, keep, kind, notebook, note='', models=(),
                feeder_source=None, data=None, parameters=None, metrics=None,
                references=(), historical=False, original_date=None, group=None)
save_training_card(run, *, mode, name, keep, notebook, note='', data=None,
                   feeder_source=None)
```

`save_experiment()` przyjmuje katalog roboczy `stage`; `mode` to `none`, `ask`, `save`, `create` lub `overwrite`. `none` pomija zapis, `ask` pyta o zapis/nazwę/wybór plików, `create` odrzuca kolizję, `overwrite` tworzy kolejną wersję bez dialogu; `save` przy kolizji uruchamia dialog. `keep` wybiera kategorie `metrics`, `tables`, `images`, `video` (pusta kolekcja zapisuje samą kartę). `kind` i `notebook` opisują typ i źródłowy notebook, `note` notatkę; `models` zawiera ścieżki wag do referencji i sum, `feeder_source` opisuje źródło paśników, `data` to słownik pochodzenia danych, `parameters` i `metrics` to słowniki, `references` ścieżki referencji. `historical=True` oznacza import, `original_date` zachowuje pierwotną datę; `group` tworzy przestrzeń rejestru. Metryki trafiają do karty tylko przy `metrics` w `keep`. Zwraca `Path` nowej wersji lub `None` po rezygnacji. Sam helper nie publikuje na HF; robi to `save_result(stage=...)`.

`save_training_card()` przyjmuje `Path` runu, tryb, nazwę, wybór kategorii i notebook jak wyżej. Opcjonalne `note`, `data`, `feeder_source` uzupełniają kartę. Tworzy historyczny opis treningu, referencje do wag i wybrane tabele/wykresy. Zwraca `Path` lub `None` jak `save_experiment()`, pozostawiając checkpointy na miejscu. Nowy trening zapisuj przez `save_result(model=..., dataset=...)`.

## Kompletne przykłady standardowych przepływów

Przykłady są kodem do świadomego uruchomienia w skonfigurowanym środowisku; przy aktualizacji tej dokumentacji nie zostały wykonane. Nazwy `jasne_v1` i `pilot` wskazują istniejące zbiory projektu; wybór zweryfikuj przez `list_datasets()`. Nowa nazwa runu musi być wolna. `device='cpu'` jest przenośnym ustawieniem przykładu; dostosuj urządzenie i batch do sprzętu.

### Detekcja świń

```python
from ultralytics import YOLO
from services.ml import (list_datasets, load_dataset, enable_checkpoints,
                         save_result, show_results)

NAME = 'yolo26n_800'
GROUP = 'resolution'
PARAMETERS = dict(epochs=100, imgsz=800, batch=4, seed=42,
                  patience=25, workers=0, device='cpu', plots=True)
list_datasets()
dataset = load_dataset('jasne_v1', task='pig')
dataset.info()
model = YOLO('yolo26n.pt')
enable_checkpoints(model, NAME, every=5, dataset=dataset, group=GROUP)
training = model.train(data=dataset.create_yaml(), **PARAMETERS)
show_results(training)
result = save_result(NAME, model=model, dataset=dataset, group=GROUP)
print(result.path)  # results/training/resolution/yolo26n_800
```

### Detekcja paśników

```python
from ultralytics import YOLO
from services.ml import (load_dataset, enable_checkpoints, prepare_dataset,
                         save_result, show_results)

NAME = 'yolo26n'
GROUP = 'models'
PARAMETERS = dict(epochs=80, imgsz=640, batch=4, seed=42,
                  patience=15, workers=0, device='cpu', plots=True)
dataset = load_dataset('jasne_v1', task='feeder')
dataset.info()
model = YOLO('yolo26n.pt')
enable_checkpoints(model, NAME, every=5, dataset=dataset, group=GROUP)
training = model.train(data=str(prepare_dataset(dataset)), **PARAMETERS)
show_results(training)
result = save_result(NAME, model=model, dataset=dataset, group=GROUP)
print(result.path)  # results/feeder_detection/training/models/yolo26n
```

Dataset musi zawierać zatwierdzone etykiety paśników. `task='feeder'` wybiera odpowiedni widok danych, model nadal wykonuje detekcję Ultralytics.

### Klasyfikacja jedzenia

```python
from ultralytics import YOLO
from services.ml import (load_dataset, prepare_dataset, enable_checkpoints,
                         save_result, show_results)

NAME = 'margin_025'
GROUP = 'context'
PARAMETERS = dict(epochs=60, imgsz=224, batch=16, seed=42,
                  patience=12, workers=0, device='cpu', plots=True,
                  scale=0.0, erasing=0.0, auto_augment=None)
dataset = load_dataset('pilot', task='eating', size=224,
                       variant='margin_0.25', mark_target=True, classes='binary')
dataset.info()
model = YOLO('yolo26n-cls.pt')
enable_checkpoints(model, NAME, every=5, dataset=dataset, group=GROUP)
training = model.train(data=str(prepare_dataset(dataset)), **PARAMETERS)
show_results(training)
result = save_result(NAME, model=model, dataset=dataset, group=GROUP)
print(result.path)  # results/eating_classification/training/context/margin_025
```

Zamrożony protokół zachowuje przypadki i podział. Reprezentację przygotowuje usługa danych; nie eksportuj jej osobno w notebooku ani w katalogu modelu. Model klasyfikacyjny ma przyrostek `-cls`.

### Wznowienie przerwanego treningu

Ten przykład uruchom zamiast rozpoczynania nowego treningu o tej samej nazwie. Dotyczy istniejącego, nieukończonego checkpointu.

```python
from configs.settings import ROOT
from services.ml import load_result, save_result, show_results

NAME = 'yolo26n_800'
GROUP = 'resolution'
result = load_result(NAME, group=GROUP, task='pig')
dataset = result.load_dataset()
model = result.load_model('last')  # konfiguruje wznowienie i checkpointy
training = model.train(resume=True, device='cpu', plots=True)
show_results(training)
key = result.path.relative_to(ROOT / 'results').as_posix()
result = save_result(key, model=model, dataset=dataset)
```

Nie wywołuj drugi raz `enable_checkpoints()`. Podczas wznowienia zachowaj dane, model i parametry zapisanej sesji; implementacja pozwala zmieniać `device` i `plots`. Do końcowego zapisu użyto pełnej ścieżki, aby działał również dla starszego katalogu i metadanych grupy. Gdy karta wyniku została już wcześniej zapisana, ponowny zapis wymaga świadomego `overwrite=True`; nie dodawaj go automatycznie do każdego wznowienia.

Na drugim komputerze `load_result()` może pobrać brakujący wynik z HF, a `load_dataset()` odtworzyć jego referencję. Wymaga to dostępu do repozytorium i dostępnych źródeł. Niskopoziomowy `restore_training()` pozostaje opisany wyżej. Brak optymalizatora lub ukończony run wyklucza `resume=True`; dalsze uczenie z `best.pt` to nowy eksperyment fine-tuningu.

### Porównanie całej grupy oraz wskazanych ocen

```python
from services.ml import list_results, compare_results, load_result

GROUP = 'resolution'
TASK = 'pig'
results = list_results(task=TASK, group=GROUP)
comparison = compare_results(group=GROUP, task=TASK)

# Pojedynczy eksperyment: task rozróżnia takie same nazwy w różnych zadaniach.
selected = load_result('yolo26n_800', group=GROUP, task=TASK)
print(selected.parameters())
print(selected.metrics())

# Wzorzec obejmuje lokalnie dostępne runy w tej grupie.
variants = compare_results('yolo26n_*', group=GROUP, task=TASK)
# Zapisane oceny potomne porównuj jawnie (jeśli już istnieją):
# evaluations = compare_results([
#     'training/resolution/yolo26n_640/evaluations/val',
#     'training/resolution/yolo26n_800/evaluations/val',
# ], task='pig', group=GROUP)
```

Filtr zadania i grupy nie gwarantuje identycznego zbioru: sprawdź sygnatury, części danych i ostrzeżenia. Porównanie historii treningu różni się od porównania osobno zapisanych ocen `best.pt`.

### Nowy nazwany podzbiór i osobna walidacja

```python
from services.ml import new_dataset, load_dataset

base = load_dataset('jasne_v1', task='pig')
small = new_dataset('jasne_polowa_01', base=base,
                    train_fraction=0.5, seed=42)
small.info()
```

Nowa nazwa opisuje nowy skład danych, a nie grupę eksperymentu. Dane przygotowuje wspólna infrastruktura. Nie kopiuj drzewa datasetu w celu jego nazwania.

```python
from services.ml import load_result, prepare_dataset, save_result, show_results

result = load_result('yolo26n_800', group='resolution', task='pig')
dataset = result.load_dataset()
result.check_split(dataset, 'val')
model = result.load_model('best')
metrics = model.val(data=str(prepare_dataset(dataset)), split='val', device='cpu')
show_results(metrics)
evaluation = save_result('val', parent=result, dataset=dataset,
                         metrics=metrics, split='val',
                         parameters=dict(device='cpu'))
print(evaluation.path)  # .../yolo26n_800/evaluations/val
```

Dla samodzielnej tabeli stosuj `save_result('analiza_01', table=frame, group='analyses')`. Bez rodzica wynik analizy trafia do `results/experiments/analyses/analiza_01/`; grupa treningu nie zmienia struktury datasetów.
