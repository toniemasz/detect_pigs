# Gdzie zapisują się dane

```text
data/
├── metadata/
│   ├── recordings.json          # aktualny rejestr nagrań
│   └── datasets.json            # nazwane, wersjonowane zbiory
├── videos/                      # źródła filmów lub dowiązanie
├── frames/<rec_ID>/
│   ├── extraction.json          # parametry i postęp ekstrakcji
│   ├── <frame_ID>.jpg           # obraz po wycięciu ROI
│   ├── <frame_ID>.json          # opis klatki i snapshot metadanych
│   ├── labels/<frame_ID>.txt    # aktualne ramki świń
│   └── feeder/                  # oznaczenia paśników
├── exports/                     # ZIP zdjęć i manifesty do importu
├── imports/                     # źródła i raporty zatwierdzonych importów
└── backups/                     # istniejące kopie rejestrów wykonywane przez narzędzia

results/
├── frozen/eating/<protokół>/vN.json  # zatwierdzone przypadki, źródła i przydział kojców
├── runs/<grupa>/<wariant>/       # nowe binarne treningi porównawcze
├── cache/eating/                 # odtwarzalne wycinki i katalogi wejściowe YOLO
├── training/                    # treningi detektora świń
├── feeder_detection/            # detekcja paśników
├── pig_feeder_contact/          # kontakt
├── eating_classification/       # zbiory i klasyfikacja jedzenia
├── annotation_review/           # kolejki przeglądu brakujących ramek
├── experiments/                 # wybrane, wersjonowane wyniki i indeks
└── ...                          # predykcja, tracking, XAI i wcześniejsze wyniki
```

Porządkowanie pipeline’ów nie przenosi danych, modeli ani wyników. Lokalizacje
wyznacza `configs/settings.py`; ścieżki kodu nie są ścieżkami zbiorów.
Istniejące pliki `.backup` pozostają na miejscu. Nie utworzono kopii kodu.

## Nagrania i klatki

Nagranie ma stabilne ID, np. `rec_0001`. Rejestr przechowuje jego lokalizację,
metadane i informacje o ROI. Klatki są powiązane z nagraniem przez ID i manifest
`extraction.json`. Nazwy JPG i TXT muszą odpowiadać sobie.
Numery klatek są liczone od zera; przy zmiennym FPS czas jest przybliżony.

ROI może być prostokątem, całym kadrem lub wielokątem. Piksele poza wielokątem
są maskowane. Nie zmieniaj geometrii istniejących klatek z anotacjami.
Późniejsza edycja rejestru nie przepisuje historycznych opisów klatek.

`data/videos` może wskazywać folder chmurowy. Jego dostępność jest potrzebna do
odczytu filmu, ale nie do korzystania z wcześniej zapisanych klatek.
Nie usuwaj filmów w folderze synchronizowanym w celu zwolnienia miejsca.

## Anotacje

Wiersz etykiety świni ma postać `0 cx cy width height`; współrzędne są
znormalizowane do wyciętego obrazu. Pusta etykieta oznacza potwierdzony brak
świń tylko razem z odpowiednim zatwierdzeniem (`reviewed_negative`).

Importer sprawdza powiązanie z lokalnymi klatkami, manifestami i sumami kontrolnymi.
Konflikt istniejącej etykiety nie jest automatycznie nadpisywany. Lokalny edytor
pozwala jawnie zatwierdzić zmianę całego zestawu ramek zdjęcia.
Predykcja modelu jest propozycją, nie zatwierdzoną anotacją.

## Wersje zbiorów

Strona [podziału danych](../pipelines/03%20podział%20danych/podzial_danych_treningowych.py) zapisuje
kolejne wersje w `datasets.json`. Wersja obejmuje podział całych nagrań, cele
procentowe, listę zdjęć, ich sumy i treść etykiet. Notebook nie losuje nowego podziału.
`configs/split.yaml` oraz dawne `dataset_split` pozostają informacjami historycznymi.

Po poprawieniu anotacji zapisz nową wersję zbioru. Treningi ze starszej wersji
zachowują stare etykiety. Zdjęcia nie są kopiowane do katalogu wersji, więc należy
zachować ich oryginalne pliki; zmiana obrazu jest wykrywana przez sumę kontrolną.

## Wyniki i Git

Wagi i historia treningu pozostają w jego katalogu. Rejestr eksperymentów
przechowuje tylko wybrane przez użytkownika karty i raporty. Starsze wersje kart
pozostają dostępne. Nie zmieniamy historycznych wyników po zmianie zbioru.

`data/`, `results/`, pliki wag i lokalne środowiska są ignorowane przez Git.
Push kodu na GitHub nie jest kopią danych ani wyników. Sekretów dostępu do chmury
nie należy dodawać do repozytorium ani pakietów eksportu.

## Nazwane zbiory i migracja

Nowe definicje i przygotowane wejścia są w `data/datasets/<nazwa>/`. Nazwa jest niezmienna. Zmiana składu wymaga nowej nazwy. Historyczny `metadata/datasets.json` służy wyłącznie do odczytu dawnych referencji. Starsze wpisy otrzymują nazwy z sufiksem `__legacy_vN`. Najnowszy dawny wpis zachowuje dotychczasową nazwę.

`prepare_dataset(dataset)` z `services.ml` zwraca YAML detekcji lub katalog klasyfikacji. Warianty zadania, reprezentacje, podzbiory i foldy mają odrębne nazwy przygotowanego wejścia ze skrótem tożsamości. Powtórne wywołanie sprawdza istniejące pliki. `prepared.json` przechowuje ich sumy, a `dataset_ref.json` w katalogu runu zawiera nazwę i sumę manifestu.

Każda kombinacja train, val i test jest dopuszczalna. Zbiór bez train służy do oceny. Trening z samym train wymaga ustawień wspieranych przez używaną bibliotekę modelu. Model można oceniać na innym nazwanym zbiorze. Przed oceną sprawdź niezależność przez `result.check_split(evaluation, "val")` lub `"test"`.

Migrację wykonuje `services.datasets.migrate_datasets()`. Porównuje listy próbek, obrazy i etykiety, przenosi przygotowane wejścia i zostawia kompatybilne odnośniki w dawnych lokalizacjach. Identyczne wycinki współdzielą lokalne pliki. Raport jest w `data/datasets/.migration.json`. Przypisania i oryginały w `data/frames` zachowują swoją zawartość.

Na HF nowe wejścia są w `datasets/<nazwa>/`, a historyczne wyniki pozostają w dotychczasowych ścieżkach. Obrazy detekcji wskazują źródła `frames/` przez `image_sources.json`. Kolejne eksperymenty synchronizują wspólny zbiór, pomijając identyczne pliki. Wznowienie korzysta z `dataset_ref.json` i sprawdza manifest przed otwarciem checkpointu.

## Uporządkowany katalog zbiorów

Katalog `data/datasets/` zawiera sześć głównych grup.

- `jasne` — pełny zbiór 317/67/78 zdjęć. W środku są osobno `pasniki`, `podzbiory` i `cv`.
- `mieszane` — zbiór jasnych i ciemnych nagrań.
- `ciemne_test` — niezależne dane testowe.
- `jasne_trening_ciemne_test` — zapisany podział jasnego treningu i ciemnego testu.
- `detekcja_historyczna` — wspólny zbiór pierwszych modeli, dwa odmienne foldy oraz paśniki.
- `jedzenie` — pilotaże, otoczenie, rozdzielczości, krzywe uczenia i sekwencje.

`load_dataset("jasne")` korzysta z czytelnej nazwy. Starsze nazwy i skróty są rozwiązywane przez ukrytą `.aliases.json`. Ta mapa pozwala odczytywać istniejące wyniki bez dodatkowych katalogów z kopiami danych. Identyczne podziały współdzielą przygotowane wejście. Zbiory i runy utworzone wyłącznie do weryfikacji zostały usunięte. Raport migracji jest w `.migration.json`.

## Kontrola synchronizacji

`hf.sync(dry_run=True)` porównuje pliki z HF bez publikacji. YAML przygotowanego zbioru jest porównywany w przenośnej postaci, a po pobraniu otrzymuje lokalną ścieżkę. `hf.sync_named_dataset(folder, dry_run=True)` sprawdza pojedynczy zbiór. Zagnieżdżone podzbiory mają własne manifesty. Obrazy detekcji są pobierane z `frames/` i łączone dowiązaniami. Zmiana zawartości zapieczętowanego zbioru zatrzymuje synchronizację i wymaga nowej nazwy. Gotowe wycinki klasyfikacyjne mogą być odtworzone bez ponownego odczytu źródłowych filmów.

Testy regresji synchronizacji są w `tests/test_named_dataset_sync.py` i `tests/test_training_sync.py`. Używają katalogów tymczasowych i symulowanego repozytorium, bez publikacji danych do usług zewnętrznych.
