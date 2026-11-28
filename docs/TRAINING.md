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
2. Dla klasyfikacji udostępnij ten sam eksport z manifestem i wycinkami. Ustaw lokalne `DATASET`. Checkpoint HF zawiera wyniki treningu. Wycinki są częścią osobnego eksportu.
3. Wybierz tę samą nazwę treningu, `MODE = 'resume'` i dodatnie `HF_EVERY`. Przy braku lokalnego katalogu notebook odtwarza checkpoint z konkretnej rewizji. Detekcja ponownie buduje obrazy i etykiety z zapisanej wersji oraz porównuje listy i sumy. Przy istniejącym katalogu używany jest lokalny checkpoint.
4. Jeśli chcesz kontynuować lokalnie bez dalszych wysyłek, wywołaj najpierw `restore_training(RUN)` z `services.training` w pustym miejscu docelowym, potem ustaw `HF_EVERY = 0`. W Colabie zadbaj o zachowanie lokalnego katalogu wyników przed utratą runtime.

Historia sprzed tej zmiany może nie zawierać wspólnego manifestu klasyfikacji lub snapshotu odtwarzalnego z zamrożonych danych. Taki przebieg można nadal otworzyć w oryginalnym środowisku, zaimportować jego metryki lub użyć zachowanych wag.

## Prywatny projekt Weights & Biases

W środowisku procesu notebooka ustaw `WANDB_ENTITY` na właściciela projektu i `WANDB_API_KEY` na jego klucz. W Colabie możesz pobrać klucz z Secrets. Integracja używa hostowanego W&B i projektu `detect_pigs`. Przy pierwszym połączeniu sprawdza widoczność projektu lub żąda utworzenia prywatnego projektu. Błąd połączenia lub brak potwierdzenia prywatności pozostawia metryki lokalnie.

Grupy `pig`, `feeder` i `eating` odpowiadają zadaniom. Model startowy, SHA wag, Git commit, wersja i sumy zbioru oraz parametry trafiają do konfiguracji. `hf_catalog_revision` wskazuje rewizję zweryfikowaną względem lokalnego katalogu danych. Może być pusta dla lokalnej kopii o niepotwierdzonym pochodzeniu. Po udanej publikacji checkpointu w podsumowaniu pojawia się link do wyników na HF.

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
