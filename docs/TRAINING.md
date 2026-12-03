# Trening YOLO i eksperymenty

W katalogu projektu zainstaluj środowisko dla Pythona 3.11–3.13. Opcjonalny dodatek `wandb` służy do publikowania metryk.

```sh
python -m pip install -e ".[train,annotate,notebook,wandb]"
```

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
enable_checkpoints(model, "rozdzielczosc_800", every=5, dataset=dataset)
training = model.train(data=dataset.create_yaml(), **parameters)
show_results(training)
result = save_result("rozdzielczosc_800", model=model, dataset=dataset)
```

`result.info()` pokazuje konfigurację i pochodzenie. `result.parameters()` i `result.metrics()` zwracają słowniki. `result.plot()` pokazuje historię i zapisane wykresy. Możesz zapisać osobno pomiary, predykcje, tabelę lub pliki.

```python
result = load_result("rozdzielczosc_800")
dataset = result.load_dataset()
model = result.load_model()
metrics = model.val(data=dataset.create_yaml(), split="val")
save_result("walidacja_01", parent=result, dataset=dataset, split="val", metrics=metrics)
predictions = model.predict(source=dataset.get_images("val"), conf=0.25)
save_result("predykcja_01", parent=result, dataset=dataset, split="val", predictions=predictions)
# save_result("analiza_01", table=ramka_danych, files=[sciezka_filmu])
```

Przy ocenie na osobnym zbiorze wywołaj `result.check_split(dataset, "test")`. Sprawdza nagrania i kojce widziane przez model. Do wyboru wariantu służy walidacja. Wagi rodzica są współdzielone przez kolejne oceny. Przy powtarzających się krótkich nazwach podaj ścieżkę względem `results/`.

## Checkpointy i drugi komputer

`every=5` włącza wysyłkę po pierwszej epoce, co pięć epok i po ukończeniu. `every=0` wyłącza wysyłki podczas treningu. Jawny `save_result()` i zapis nowego zbioru podejmują próbę synchronizacji. Błąd połączenia jest raportowany przy zachowanym zapisie lokalnym. Zdalny zapis wymaga uprawnień do repozytorium HF.

```python
result = load_result("rozdzielczosc_800")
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

Dokumentacja dostawcy obejmuje konfigurację runów, wznawianie i śledzenie eksperymentów w planie Free. [W&B SDK](https://docs.wandb.ai/models/ref/python/functions/init) · [Wznawianie runów](https://docs.wandb.ai/models/runs/resuming) · [Cennik](https://wandb.ai/site/pricing)

## Nowy eksperyment klasyfikacji

1. Otwórz `pipelines/kontakt_i_jedzenie/otoczenie.ipynb`. Na początku ustaw np. `MODEL = 'yolo26n-cls.pt'`, `MARGINS = [0, 0.25, 0.5, 1.0]`, `EPOCHS = 60` i `IMGSZ = 224`. Ustaw `HF_EVERY = 5`, jeśli checkpointy mają trafiać na HF.
2. `load_dataset("pilot")` wybiera zapisany protokół z katalogu zamrożonych przypadków. Aby zebrać nową wersję badań pod osobną nazwą, użyj `new_dataset("pilot_nowy", task="eating", base="jasne_v1", review=REVIEW, validation_recording="rec_0002")`. Parametr `validation_recording` przenosi cały kojec do walidacji.
3. Dla każdej reprezentacji podaj rozmiar i wariant w `load_dataset`, np. `size=224, variant="margin_0.25", mark_target=True`. Funkcja `prepare_input` w usłudze klasyfikacji obsługuje wspólny cache. Warianty mają osobne katalogi, konfiguracje i UUID.
4. Metryki binarne odnoszą się do klas `not_eating`, `eating`. Eksport trzyklasowy udostępnia foldery `eating`, `not_eating`, `unknown`. Samodzielne oceny i wybór progów pozostają w notebookach badawczych.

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
