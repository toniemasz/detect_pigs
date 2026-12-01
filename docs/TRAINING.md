# Trening YOLO i eksperymenty

W katalogu projektu zainstaluj środowisko dla Pythona 3.11–3.13. Opcjonalny dodatek `wandb` służy do publikowania metryk.

```sh
python -m pip install -e ".[train,annotate,notebook,wandb]"
```

## Wybór treningu

| Zadanie | Notebook | Dane |
|---|---|---|
| Detekcja świń | [05_trening_zwykly](../pipelines/detekcja_swin/05_trening_zwykly.ipynb) | Wskazana nazwa i wersja zbioru. |
| CV świń | [05_pig_train](../pipelines/detekcja_swin/05_pig_train.ipynb) | Rotacja całych kojców z train i val. Każdy fold ma osobny run. |
| Detekcja paśników | [09_feeder_train](../pipelines/detekcja_pasnikow/09_feeder_train.ipynb) | Nagrania z oznaczeniami paśnika w zamrożonej wersji. Tabela pokazuje ich pokrycie. |
| Klasyfikacja jedzenia | [03_eating_train](../pipelines/kontakt_i_jedzenie/03_eating_train.ipynb) | Eksport z notebooka 02. Każdy wariant ma własne wagi i historię. |
| Krzywa uczenia | [learning_curve](../pipelines/detekcja_swin/learning_curve.ipynb) | Kolejne wielkości części treningowej tego samego eksperymentu. |

Ustawienia modelu i urządzenia znajdują się na początku notebooka. Podział nagrań i nową wersję etykiet zapisujesz na stronie `pipelines/dane/podzial_danych_treningowych.py`. Samo przygotowanie zbioru świń można uruchomić poleceniem `python -m pipelines.dane.prepare_dataset nowy_trening --dataset jasne_v1 --version 1`.

| MODE | Wagi | Tożsamość eksperymentu |
|---|---|---|
| `new` | Model startowy wskazany w notebooku | Nowy katalog i ID W&B. |
| `resume` | `weights/last.pt` ze stanem optymalizatora i numerem epoki | Ten sam katalog, zbiór i ID. Konfiguracja uczenia pochodzi z checkpointu. |
| `finetune` | Lokalne wagi wcześniejszego treningu. Dla detekcji podaj ścieżkę do wag eksperymentu z zapisanym podziałem. Dla klasyfikacji ustaw `PARENT`. | Nowy katalog i ID. Sprawdzana jest rozłączność danych oceny z danymi modeli źródłowych. |

W CV `MODE = None` automatycznie wybiera nowy trening lub wznowienie dla każdego foldu. Można też wskazać tryb jawnie. Dla zakończonych wag, z których YOLO usunęło optymalizator, kolejnym treningiem jest `finetune`.

## Checkpointy i drugi komputer

`HF_EVERY = 0` oznacza trening lokalny. Wartość dodatnia, np. `5`, włącza publikację po pierwszej epoce, co pięć epok oraz po końcowej walidacji. Wymaga dostępu do prywatnego datasetu `toniemasz/pig_detect` i uprawnień zapisu wyników. Wagi obu klasyfikatorów trafiają do oddzielnych katalogów wariantów. Wspólny `experiment.json` opisuje ich pochodzenie. Program sprawdza wersję zdalnego katalogu przed zapisem. Znacznik `completed.txt` powstaje w tym samym commicie co wyniki końcowe.

1. Na drugim komputerze lub w Colabie przygotuj środowisko projektu. Dla detekcji pobierz klatki i katalog wersji, np. `hf.download_data(revision="SHA_DANYCH")` po `from services import huggingface as hf`. Pobieranie sprawdza rozmiary i sumy plików. Identyczne pliki zostają pominięte.
2. Dla historycznej klasyfikacji bez referencji do zamrożonych przypadków udostępnij ten sam eksport z manifestem i wycinkami. Ustaw lokalne `DATASET`. Checkpoint HF zawiera wyniki treningu. Wycinki są częścią osobnego eksportu.
3. Wybierz tę samą nazwę treningu, `MODE = 'resume'` i dodatnie `HF_EVERY`. Przy braku lokalnego katalogu notebook odtwarza checkpoint z konkretnej rewizji. Detekcja ponownie buduje obrazy i etykiety z zapisanej wersji oraz porównuje listy i sumy. Przy istniejącym katalogu używany jest lokalny checkpoint.
4. Jeśli chcesz kontynuować lokalnie bez dalszych wysyłek, wywołaj najpierw `restore_training(RUN)` z `services.training` w pustym miejscu docelowym, potem ustaw `HF_EVERY = 0`. W Colabie zadbaj o zachowanie lokalnego katalogu wyników przed utratą runtime.

Historia sprzed tej zmiany może nie zawierać wspólnego manifestu klasyfikacji lub snapshotu odtwarzalnego z zamrożonych danych. Taki przebieg można nadal otworzyć w oryginalnym środowisku, zaimportować jego metryki lub użyć zachowanych wag.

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
2. Pierwsze uruchomienie tworzy `results/frozen/eating/pilot/v1.json` z zatwierdzonych decyzji sesji. Następne uruchomienia czytają tę wersję. `SOURCE_VERSION` wskazuje wersję detekcji, a `DATASET_VERSION` wersję decyzji klasyfikacyjnych. W pilotażu walidację stanowi cały kojec nagrania `rec_0002` z puli treningowej detekcji. Ustawienie `validation_recording=None` w `freeze_cases` zachowuje oryginalny podział. Osobny protokół lub fold zapisuj pod osobną nazwą katalogu manifestu.
3. Komórka treningu przygotowuje wybrane reprezentacje, pomija ukończone warianty i wznawia warianty z checkpointem. Własny wariant dopisz do słownika `variants`. Do funkcji `prepare_input` przekaż rozmiar i wariant, np. `variant='margin_0.25', mark_target=True`. Każdy przebieg ma UUID zapisany w `model.yaml`. Ścieżka z nazwą wariantu i skrótem konfiguracji pozwala odnaleźć go po restarcie.
4. Komórka oceny czyta `weights/best.pt`. W notebooku 13 wpisz ścieżki raportów do `EVALUATIONS`, aby porównać oceny. `precision` i `recall` w nowych raportach klasyfikacji są średnimi po klasach. Macierz binarna ma kolejność `not_eating`, `eating`. W eksporcie trzyklasowym kolejność folderów YOLO to `eating`, `not_eating`, `unknown`.
5. Po dodatkowych oznaczeniach zapisz decyzje w dotychczasowym edytorze. Jeśli dodano także nagrania lub klatki, zapisz nową wersję źródłową na stronie podziału i ustaw `SOURCE_VERSION`. Zwiększ `DATASET_VERSION` i uruchom przygotowanie oraz trening. Wersja zawiera zatwierdzone przypadki wybranych klatek. Brak decyzji wyklucza przypadek, a `unknown` pozostaje dostępne do badania trzyklasowego.

Na drugim komputerze podaj względną ścieżkę runu z HF, np. skopiowaną z katalogu wyników. Przywracanie wymaga przerwanego checkpointu.

```python
from configs.settings import ROOT
from services.training import restore_training

run = ROOT / 'results' / run_relative_path
restore_training(run)
```

Dla nowej reprezentacji klasyfikacyjnej funkcja pobiera manifest i brakujące dostępne klatki, odtwarza wejście, a następnie sprawdza jego sumę. Uruchom notebook z tą samą wersją i konfiguracją. Dla sekwencji potrzebne są także oryginalne filmy, ekstrakcje i detektor o zapisanej sumie. Uruchom przygotowanie sekwencji, a następnie trening z tym samym trybem ResNet. Brak źródła lub inna suma uniemożliwia potwierdzenie zgodności. Dostępność wskazanych plików na HF sprawdza odczyt `hf.verify_remote_sources(paths, ROOT / 'data')`.

Aby dosłać ukończony lokalnie run, wywołaj `hf.upload_checkpoint(run, run_relative_path, completed=True)` i sprawdź podgląd. Do zapisu użyj `dry_run=False` oraz `expected_revision` z podglądu. Znacznik zakończenia chroni checkpoint. Późniejsze, niezależne oceny można dosłać przez `hf.upload_results`. Metryki W&B można ponownie wysłać poleceniem `python -m services.wandb_tracking ŚCIEŻKA_RUNU`.
