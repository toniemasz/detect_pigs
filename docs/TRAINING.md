# Trening z wybranych źródeł

W `configs/training.py` wybierasz `SELECTED_SOURCES`: `["FaroPigSeg"]`,
`["MojeNagrania"]` albo `["FaroPigSeg", "MojeNagrania"]`.
`RUN_NAME` jest nazwą konkretnego eksperymentu; każdy nowy eksport wymaga nowej nazwy.
`MODEL` wskazuje lokalne wagi startowe, np. `models/best.pt`. Są używane do dalszego
treningu i nie zostają nadpisane. `PARAMETERS` zawiera epoki, rozmiar obrazu,
batch i urządzenie. Domyślnie CPU; `mps` ustaw tylko na obsługiwanym Apple Silicon.

## Układ źródeł

```text
data/labeled/
├── images/                      # własne zdjęcia zatwierdzone w Label Studio
├── labels/                      # ich etykiety detekcji z kroku 05
├── FaroPigSeg/                  # oryginalny pobrany zbiór; pozostaje bez zmian
│   ├── data.yaml
│   ├── train/{images,labels}/
│   ├── val/{images,labels}/
│   └── test/{images,labels}/
└── KolejneZrodlo/                # kolejny pobrany zbiór w tym samym układzie
    ├── data.yaml
    ├── train/{images,labels}/
    ├── val/{images,labels}/
    └── test/{images,labels}/     # opcjonalny
```

Nowy zbiór rozpakuj do osobnego folderu i dopisz wpis do `SOURCES`:
ścieżkę `path` oraz `label_format="detect"` lub `"segment"`.
Potem dopisz jego nazwę do `SELECTED_SOURCES`. Źródła muszą używać klasy **0 = pig**;
inne mapowania wymagają wcześniejszego, jawnego przygotowania osobnego eksportu.
Pobieranie nowych źródeł nie jest automatyczne.

Obsługujemy powyższy układ katalogów z podziałami, a nie dowolne ścieżki lub
skrypty `download` z obcego YAML. `data.yaml` źródła służy do sprawdzenia klasy.
Zachowujemy gotowe podziały pobranych danych i nigdy nie losujemy ich ponownie.

FaroPigSeg zawiera 1039 zdjęć treningowych, 319 walidacyjnych i 160 testowych.
Jego etykiety są wielokątami. Dla `TASK="detect"` eksport zapisuje najmniejszy
prostokąt obejmujący każdy wielokąt; wielokąty w źródle pozostają bez zmian.
To aproksymacja ramek z segmentacji. Dla `TASK="segment"` zachowuje wielokąty,
ale wtedy wymagane są wagi modelu segmentacji i segmentacyjne etykiety każdego źródła.

## Własne dane

Najpierw zatwierdź anotacje w Label Studio i uruchom krok 05. Dopiero eksport
`data/labeled/images` + `labels` jest źródłem treningowym; `unlabeled` i predykcje
YOLO nie są używane jako prawdziwe etykiety.

We wpisie `MojeNagrania` uzupełnij `recordings` ID nagrań, przykładowo:
`train: ["REC_0001", "REC_0002"]`, `val: ["REC_0003"]`, `test: ["REC_0004"]`.
W konfiguracji są to zwykłe listy w słowniku Pythona. Użyj istniejących ID z
`data/recordings.json`; przykładowe ID nie oznaczają, że te nagrania już istnieją.
Wybierane są wyłącznie zatwierdzone, wyeksportowane klatki tych nagrań.
Lista pusta oznacza brak nagrań w danej grupie.

Jedno nagranie może należeć tylko do jednego podziału. Chroni to przed
losowym rozdzieleniem niemal identycznych sąsiednich klatek między train i val.
Gdy wybierasz tylko własne dane, potrzebujesz danych train i val — najlepiej
z niezależnych sesji. Przy łączeniu źródeł walidacja może pochodzić z innego źródła.
Pilnuj także rozdzielenia podobnych sesji/kamer i duplikatów między pobranymi zbiorami:
skrypt nie porównuje zawartości zdjęć. W chwili sprawdzenia własny eksport jest pusty.

## Przygotowanie i uruchomienie

1. Ustaw źródła, `RUN_NAME`, lokalne wagi i parametry w `configs/training.py`.
2. Uruchom `pipelines/07_train.py` w PyCharm. Z `PREPARE_ONLY=True` sprawdza pary,
   klasy i geometrię etykiet, potem tworzy dowiązania zdjęć i osobny eksport etykiet. Nie dekoduje zdjęć;
   uszkodzony obraz może zostać wykryty dopiero przez Ultralytics.
3. Sprawdź `selection.json` i wyeksportowane dane w katalogu przebiegu.
4. Aby trenować, zmień `PREPARE_ONLY=False` i uruchom krok 07 ponownie.
   Użyje przygotowanego eksportu. Jeśli go jeszcze nie ma, najpierw go przygotuje.
   Wyświetli orientacyjny czas i zapyta `Czy rozpocząć trening? [tak/N]`.
   Dopiero wpisanie `tak` uruchamia model; Enter i inne odpowiedzi anulują trening.

```text
runs/train/<RUN_NAME>/
├── data.yaml                    # ścieżki przygotowanego eksportu dla YOLO
├── selection.json               # źródła, podziały, liczby, ścieżki i hashe etykiet
├── dataset/
│   ├── train/{images,labels}/<źródło>/
│   ├── val/{images,labels}/<źródło>/
│   └── test/{images,labels}/<źródło>/
├── training.json                # wagi startowe i zadane parametry treningu
└── results/                     # Ultralytics: metryki, wykresy i ustawienia
    └── weights/{best,last}.pt
```

Nazwy źródeł w eksporcie zapobiegają kolizjom nazw zdjęć. Zdjęcia są dowiązaniami
symbolicznymi do oryginałów, więc nie zajmują ponownie miejsca na zawartość obrazów.
Nie przenoś, nie usuwaj ani nie zastępuj zdjęć źródłowych podczas korzystania z eksportu:
zmiana zdjęcia jest widoczna także przez dowiązanie. Etykiety są zapisywane osobno,
więc późniejsza synchronizacja Label Studio ich nie zmieni. Trening używa `cache=False`,
aby nie tworzyć dodatkowych kopii obrazów w cache dyskowym. Wagi i wyniki nadal zajmują miejsce.
Wcześniej przygotowane katalogi z kopiami zdjęć pozostają bez zmian; oszczędny eksport
powstaje dla nowych `RUN_NAME`. Nie usuwamy automatycznie wcześniejszych danych.
Zmiana źródeł, podziałów lub zadania wymaga nowego `RUN_NAME` i nowego eksportu.
Nie nadpisujemy istniejących wyników i nie wznawiamy treningu automatycznie.
Przerwany eksport może zostawić niekompletny katalog — wybierz nową nazwę po
usunięciu przyczyny błędu. Błędy nie są ignorowane przez `try/except`.

## Przewidywany czas

Przed potwierdzeniem skrypt podaje liczbę zdjęć train i val, epoki, model,
urządzenie, batch, rozmiar obrazu oraz zakres czasu w godzinach i minutach.
Liczy pełną liczbę epok z walidacją i narzutem czasu, bez testu.
Założenia są w `configs/training.py → ESTIMATION`: minimalna i maksymalna liczba
zdjęć na sekundę dla train i val oraz `overhead_fraction`.

To przybliżenie z założeń, **nie benchmark** ani pomiar bieżącego modelu i sprzętu.
Wartości domyślne nie są skalibrowane; dobierz je do zaobserwowanej wydajności.
Przy większym modelu, innym urządzeniu, rozmiarze obrazu lub batchu trzeba je zmienić.
Pierwszy start, augmentacje i liczba obiektów wpływają na czas; wynik może być poza
zakresem. Early stopping może zakończyć trening wcześniej. Skrypt nie wykonuje
próbnych epok przed potwierdzeniem. Po odmowie pozostają tylko przygotowane dane.

Test pozostaje osobną grupą i nie służy do doboru wag podczas treningu.
Ten krok nie uruchamia osobnej oceny testowej. Nowy model z
`results/weights/best.pt` możesz wskazać w kroku 03 zamiast `models/best.pt`.

Format danych i parametry: [Ultralytics — dane detekcji](https://docs.ultralytics.com/datasets/detect/),
[Ultralytics — trening](https://docs.ultralytics.com/modes/train/).
