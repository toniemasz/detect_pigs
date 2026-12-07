# detect_pigs na Kaggle

GitHub przechowuje kod, Hugging Face dane i wyniki, a Kaggle uruchamia trening. Nie uruchamiaj tego samego runu równolegle na Kaggle i na Windowsie.

## 1. Ustaw notebook

W [nowym notebooku Kaggle](https://www.kaggle.com/code/new) wybierz **GPU** i włącz **Internet**. W **Secrets** dodaj `HF_TOKEN` i udostępnij go notebookowi. Token musi mieć prawo odczytu danych, a do publikowania wyników i checkpointów także prawo zapisu. Nie wklejaj jego wartości do kodu.

## 2. Pobierz repo

```python
!test -d /kaggle/working/detect_pigs/.git || git clone https://github.com/toniemasz/detect_pigs.git /kaggle/working/detect_pigs
%cd /kaggle/working/detect_pigs
```

Jeśli masz już starszy klon, uruchom `!git pull --ff-only` po `%cd`.

## 3. Zainstaluj zależności


```python
%pip install -r requirements.txt
```

Zostaw PyTorch i TorchVision z Kaggle. Nie kopiuj pakietów `+cu126` z Windowsa. Jeśli wznawiasz konkretny run, sprawdź wersję Ultralytics w jego `model.yaml`. `8.4.230` to wersja pokazana na Windowsie.

## 4. Zaloguj się do HF

[Otwórz notebook do synchronizacji danych](pipelines/hugging_face_sync.ipynb)

## 5. Przygotuj dane

```python
from services.ml import load_dataset, prepare_dataset

DATASET = "jasne"
DATASET_VERSION = None
GROUP = "detekcja_swin"

dataset = load_dataset(
    DATASET, version=DATASET_VERSION, task="pig", prepare_splits=("train", "val")
)
data = prepare_dataset(dataset)
```

Do porównań i wznawiania użyj tej samej wersji i podziału danych co na Windowsie. `None` zostaw, jeśli zbiór nie ma numeru wersji albo świadomie chcesz wczytać najnowszą wersję. Nie musisz pobierać całego repozytorium danych z Hugging Face.

## 6. Uruchom trening

1. Wklej komórki z `pipelines/treningi/02_modele_i_rozdzielczosci.ipynb` z poprawioną pętlą używającą `inspect_training()`. Na Kaggle wybierz tylko runy, których nie trenujesz równolegle na Windowsie.
2. Zachowaj te same parametry porównania, np. `EPOCHS = 500` i `PATIENCE = 50`. Porównuj metryki na tej samej walidacji. Czasy treningu na różnych kartach zapisuj osobno.
3. `every=0` oznacza publikację dopiero po zakończeniu runu przez `save_result()`. Przy `every=5` checkpoint jest wysyłany także w trakcie treningu. Sprawdź, czy faktycznie dotarł na HF.
4. Przenosząc przerwany run, zatrzymaj poprzednią sesję po potwierdzonym zapisie checkpointu na HF. Użyj tego samego klucza `training/{GROUP}/{RUN_NAME}` i sprawdź w logu, czy trening rusza od kolejnej epoki.
5. Zapisuj końcowy wynik przez `save_result(..., overwrite=False)`. Nie włączaj nadpisania tylko po to, żeby ominąć kolizję nazw.

## 7. Zamknij przeglądarkę bez przerywania treningu

Wybierz **Save Version → Save & Run All**. Poczekaj na status `Queued` lub `Running`. Możesz zamknąć kartę, ale limity sesji i GPU nadal obowiązują.