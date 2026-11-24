# Trening na zapisanej wersji zbioru

## Przygotowanie

Używaj środowiska projektu z Pythonem 3.11–3.13. Przy pierwszej instalacji,
z katalogu głównego: `python -m pip install -e ".[train,annotate,notebook]"`.
W PyCharm i notebookach wybierz ten sam interpreter. Nie instaluj pakietów ponownie,
jeśli środowisko już działa.

Podział nagrań zmieniaj tylko na stronie:

```sh
python pipelines/dane/podzial_danych_treningowych.py
```

Zapis tworzy nową wersję zbioru. Po poprawieniu etykiet zapisz nową wersję bez
przesuwania nagrań. Stara wersja nadal wskazuje dawne etykiety i klatki.

## Detekcja świń

Otwórz [05_trening_zwykly.ipynb](../pipelines/detekcja_swin/05_trening_zwykly.ipynb).
Wybierz `DATASET_NAME`, `DATASET_VERSION`, wolną nazwę `NAME`, model startowy,
urządzenie i parametry. Dla nowego treningu ustaw `RESUME = False`.
Nie zmieniaj istniejącej nazwy treningu, aby uruchomić inny zbiór.

Notebook pokazuje podział, przygotowuje dane, bezpośrednio wywołuje `model.train()`
i wyświetla metryki. Wagi startowe są wskazywane względem `settings.ROOT`,
więc położenie notebooka nie zmienia wyboru lokalnego pliku.

```text
results/training/<NAME>/
├── dataset/
│   ├── dataset.yaml
│   ├── experiment.yaml
│   ├── train.txt, val.txt, test.txt     # obecne części
│   ├── images/<część>/                # odwołania do klatek
│   └── labels/<część>/                # zamrożone etykiety
├── model.yaml
├── args.yaml
├── results.csv
└── weights/{best,last}.pt
```

`verify_dataset()` sprawdza listy, konfigurację i sumy plików przed użyciem.
Nie przenoś ani nie zastępuj zdjęć źródłowych wskazanych przez dataset.

## Wznowienie

`RESUME = True` korzysta z podziału zapisanego w katalogu treningu i `last.pt`.
Checkpoint musi zawierać stan umożliwiający kontynuację i pochodzić z tego treningu.
Zmiana anotacji w bieżących plikach nie zmienia snapshotu starego przebiegu.
Wznowienie nie jest sposobem na podmianę datasetu — nowy zbiór wymaga nowego treningu.

## Osobny wariant CV

[05_pig_train.ipynb](../pipelines/detekcja_swin/05_pig_train.ipynb) rotuje całe kojce
z puli train + val. Test jest stały. Każdy przebieg otrzymuje osobny katalog
`<NAME>_fold_<numer>`. CV nie przepisuje przydziałów w katalogu zbiorów.
Przegląd pominiętych anotacji z takimi modelami uruchamia
[06_02](../pipelines/anotacje/06_02_pig_annotation_review.ipynb).

## Ocena i zapis wyników

[06_pig_evaluate.ipynb](../pipelines/detekcja_swin/06_pig_evaluate.ipynb) pozwala
wybrać niezależnie model oraz zbiór, wersję i część. Kontroluje rozłączność kojców;
test nie może pokrywać się również z walidacją modelu.
[06_01](../pipelines/detekcja_swin/06_01_pig_errors.ipynb) pokazuje wybraną liczbę zdjęć z błędami.

`SAVE_MODE` ma wartości `ask`, `save`, `none`. `KEEP` określa wybrane grupy wyników.
Checkpointy pozostają w katalogu treningu. Karty wybranych eksperymentów trafiają
do `results/experiments/`. Porównuj modele na tej samej wersji zbioru oceny.

## Pozostałe zadania

- [Detekcja paśników](../pipelines/detekcja_pasnikow/): ten sam katalog nazwanych
  zbiorów, ale wymagane są zamrożone etykiety paśników; wyniki w `results/feeder_detection/`.
- [Jedzenie](../pipelines/kontakt_i_jedzenie/): najpierw eksport zatwierdzonych
  przypadków w `02_eating_dataset.ipynb`, potem trening na zapisanym manifeście.
  Wyniki w `results/eating_classification/`.

Samo przygotowanie danych detekcji bez treningu:

```sh
python -m pipelines.dane.prepare_dataset nowy_eksperyment --dataset jasne_v1 --version 1
```

Trening zdalny nie jest jeszcze zaimplementowany. Ta reorganizacja nie zmienia
parametrów treningów ani zawartości istniejących wyników.
