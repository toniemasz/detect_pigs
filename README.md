# detect_pigs — nagrania → metadane → JPG/JSON → Ultralytics Platform

Projekt przygotowuje lokalnie klatki do ręcznego oznaczania na [Ultralytics Platform](https://platform.ultralytics.com/home). Ten proces nie korzysta z FiftyOne ani Label Studio. Nie wymaga modelu i niczego sam nie wysyła.

## Gdzie zacząć

Pipeline’y są pogrupowane według zadania. Nazwy notebooków i zapisane w nich wyniki zostały zachowane.

| Chcę… | Otwieram |
|---|---|
| Dodać nagrania i opisać metadane | [dane/01_metadata.py](pipelines/dane/01_metadata.py) |
| Wyciąć klatki lub podejrzeć zdjęcia | [dane/02_extract_frames.py](pipelines/dane/02_extract_frames.py) |
| Ustawić zbiory treningowy, walidacyjny i testowy | [dane/podzial_danych_treningowych.py](pipelines/dane/podzial_danych_treningowych.py) |
| Wyeksportować lub zaimportować anotacje | [anotacje/](pipelines/anotacje/) — pliki 03 i 04 |
| Poprawić ramki świń | [anotacje/04_annotate_pigs.py](pipelines/anotacje/04_annotate_pigs.py) |
| Znaleźć pominięte oznaczenia przy pomocy CV | [anotacje/06_02_pig_annotation_review.ipynb](pipelines/anotacje/06_02_pig_annotation_review.ipynb) |
| Wytrenować detektor świń | [detekcja_swin/05_trening_zwykly.ipynb](pipelines/detekcja_swin/05_trening_zwykly.ipynb) |
| Uruchomić osobny wariant walidacji krzyżowej | [detekcja_swin/05_pig_train.ipynb](pipelines/detekcja_swin/05_pig_train.ipynb) |
| Ocenić model lub obejrzeć jego błędy | [detekcja_swin/](pipelines/detekcja_swin/) — notebooki 06 i 06_01 |
| Uruchomić predykcję, śledzenie lub XAI | [detekcja_swin/](pipelines/detekcja_swin/) — notebooki 07, 08 i xai_analysis |
| Pracować nad detektorem paśników | [detekcja_pasnikow/](pipelines/detekcja_pasnikow/) |
| Analizować kontakt i jedzenie | [kontakt_i_jedzenie/](pipelines/kontakt_i_jedzenie/) |
| Przejrzeć zapisane eksperymenty | [eksperymenty/13_experiments.ipynb](pipelines/eksperymenty/13_experiments.ipynb) |

Polecenia w dokumentacji uruchamiaj z głównego katalogu projektu. W PyCharm używaj
interpretera projektu, a w notebookach tego samego środowiska z instalacją `pip install -e .`.
Po przeniesieniu otwartych notebooków zamknij stare karty i otwórz pliki z nowych lokalizacji.
W istniejących konfiguracjach Run wskaż nową ścieżkę skryptu.

Logika pozostaje w `services/`. Katalogi `data/`, `results/`, lokalne wagi i historyczne
pliki `.backup` zachowały swoje miejsca. Wznowienie z HF wymaga checkpointu ze stanem optymalizatora oraz dostępu do źródeł użytej wersji. Opcjonalny prywatny projekt W&B zbiera metryki treningów.

Szczegóły: [mapa pipeline’ów](docs/PIPELINES.md), [trening](docs/TRAINING.md),
[dane](docs/DATA_MANAGEMENT.md), [architektura](ARCHITECTURE.md), [publiczne API services](docs/SERVICES.md).

## Zbiory, trening i porównanie modeli

Badanie marginesów zacznij od `pipelines/kontakt_i_jedzenie/otoczenie.ipynb`. Ustaw wersję, model, marginesy i epoki. Notebook korzysta ze wspólnej wersji przypadków i zapisuje każdy wariant w `results/runs/eating_context/`. Kolejne oznaczenia możesz zamrozić jako następną wersję. [Instrukcja treningu, wznowienia i synchronizacji](docs/TRAINING.md#nowy-eksperyment-klasyfikacji).

Uruchom `python pipelines/dane/podzial_danych_treningowych.py` (lub Run w PyCharm).
Edytor kafelkowy wymaga Streamlit >= 1.66, dostępnego w środowisku projektu.

Zapisane zbiory początkowe, wersja 1:

| Zbiór | Nagrania train / val / test | Klatki łącznie |
|---|---|---|
| `jasne_v1` | 11 / 2 / 2 | 462 |
| `mieszane_v1` | 15 / 4 / 4 | 618 |
| `ciemne_test_v1` | 0 / 0 / 2 | 45 |
| `jasne_trening_ciemne_test_v1` | 11 / 2 / 1 | 406 |

Jasny test to `rec_0019`, `rec_0023`; ciemny test to `rec_0020`, `rec_0024`.
Wspólny ciemny test jest wyłączony z obu treningów i ich walidacji. Słabe
światło rozpoznajemy po wpisie „Słabe oświetlenie” w opisie metadanych,
z wyjątkiem jaśniejszych kojców kończących się na 3 lub 4. Historyczny
`ciemne_test_v1` zachowuje pierwotny skład. Nowszy `jasne_trening_ciemne_test_v1`
ma trening i walidację z `jasne_v1`, a test tylko z `rec_0024` (22 klatki).
Nagrania `rec_0006`, `rec_0030`, `rec_0031` nie miały gotowych etykiet przy
utworzeniu tych wersji, więc pozostały poza nimi.

Na stronie wybierz zbiór i wersję. Przeciągaj kafelki między kolumnami.
Razem przenoszą się nagrania tego samego kojca już należące do zbioru.
Zmiany dotyczą szkicu. Kliknij **Przejrzyj zmiany przed zapisem**, sprawdź
listę przeniesień, zaznacz potwierdzenie i dopiero zapisz nową wersję.
Przycisk odświeżania odrzuca szkic. Nie ma ponownego losowania całości.
Propozycja dodania nagrań dotyczy tylko wskazanych nowych nagrań.

Cele procentowe są osobne dla każdego zbioru. Kolory pokazują odchylenie:
zielony do 5 punktów procentowych, pomarańczowy do 10, czerwony powyżej 10.
Zmiana celu nie przenosi nagrań. Zbiór wyłącznie testowy ma cel 0/0/100.

Przypisania, cele i zamrożone etykiety są zapisywane w
`data/metadata/datasets.json`. Każdy zapis tworzy kolejną wersję i kopię
poprzedniego katalogu w `data/backups/`. Stare wersje zachowują listę klatek
i treść etykiet; pliki obrazów pozostają w ekstrakcji i są sprawdzane sumą
kontrolną. Po dodaniu lub poprawieniu anotacji zapisz nową wersję zbioru.
Historyczne `dataset_split` w rejestrze nagrań oraz `configs/split.yaml`
nie sterują już treningiem. Nie usunięto ich ani dawnych wyników.

W `05_trening_zwykly.ipynb` wybierz `DATASET_NAME`, `DATASET_VERSION` oraz
nową nazwę treningu `NAME`. Dla porównania jasne/mieszane zachowaj model
startowy i ustawienia. Wznowienie używa danych zapisanych w eksperymencie.
`05_pig_train.ipynb` pozostaje osobnym wariantem walidacji krzyżowej po kojcach.

W `06_pig_evaluate.ipynb` wybierz niezależnie `NAME` modelu, `DATASET_NAME`,
`DATASET_VERSION` i `SPLIT`. Na przykład model `detekcja_01` możesz ocenić na
`ciemne_test_v1`, wersja 1, `test`, a później zmienić tylko nazwę modelu.
Ocena odrzuca nakładanie się nagrań lub kojców z treningiem modelu;
dla testu sprawdza również jego walidację. Notebook 07 wykonuje predykcje
na zapisanych klatkach zbioru; dawne narzędzie pojedynczego filmu lub zdjęcia
pozostaje dostępne przez `RUN_SINGLE_INPUT`.

Po zapisaniu wyniku pojawi się on na stronie: **Zbiór → Eksperymenty**.
Widok korzysta z istniejącego rejestru eksperymentów, uwzględnia wersję
zbioru i wyniku. Nie przepisuje starych metryk na nowy zbiór. Porównanie
modeli wymaga wykonania nowych ocen na tej samej wersji i części zbioru.
Notebook `13_experiments.ipynb` ma dodatkowy filtr nazwy zbioru.

Notebooki paśnika korzystają z tych samych nazwanych zbiorów, ale wymagają
uzupełnienia etykiet paśnika i zapisania nowej wersji. Przy eating wybierz
nazwany zbiór w notebooku przygotowania przypadków. Trening korzysta
z wyeksportowanego manifestu; `TEST_DATASET` w ocenie pozwala wskazać
osobny eksport do testowania, z zachowaniem progów dobranych na walidacji.

## 1. Uruchom interfejs przez Pythona

W PyCharm wybierz interpreter `.venv/bin/python` projektu `detect_pigs`. Przy pierwszym przygotowaniu środowiska zainstaluj zależności z katalogu projektu:

```sh
cd /Users/tomaszfirlej/PycharmProjects/detect_pigs
source .venv/bin/activate
python -m pip install -e .
```

Nie powtarzaj instalacji, jeżeli zależności już działają. Wymagany Python 3.11–3.13. Streamlit i OpenCV są zależnościami tego etapu; nie trzeba instalować pakietów do treningu.

Następnie uruchom `pipelines/dane/01_metadata.py` przyciskiem **Run** w PyCharm lub:

```sh
python pipelines/dane/01_metadata.py
```

Alternatywa: `python -m streamlit run pipelines/dane/01_metadata.py`.

## 2. Wrzuć filmy i uzupełnij braki

1. Przy połączeniu przez rclone dodaj oryginalne nagrania do folderu `wideo_rozpoznawanie_swin` w OneDrive (przez stronę lub aplikację OneDrive). `data/videos/` jest wtedy tylko do odczytu. W trybie lokalnym skopiuj filmy do `data/videos/`. Obsługiwane rozszerzenia: MP4, MOV, AVI, MKV, M4V, WEBM; odczyt zależy od kodeka dostępnego w OpenCV.
2. Otwórz interfejs i kliknij **Wczytaj nowe nagrania / odśwież**. Powtórz po dodaniu kolejnych filmów.
3. Program nadaje stabilne ID `rec_0001` itd. i odczytuje nagłówki techniczne. Nie zgaduje daty, lokalizacji, kamery ani liczby świń z nazwy pliku.
4. Grupy **Do uzupełnienia**, **Uzupełnione** i **Wszystkie** pokazują liczniki, zapisane pola oraz braki. Wybierz nagranie, wpisz znane metadane i kliknij **Zapisz metadane z backupem**. Po uzupełnieniu wymaganych pól nagranie przechodzi do grupy **Uzupełnione**.
5. Puste pole to `null`; liczba `0` oznacza potwierdzone zero świń. Pole opisu jest opcjonalne. Wymagane pola ustawiono w `configs/settings.py`.

Rejestr to `data/metadata/recordings.json`. Zapis zachowuje poprzednią wersję w `data/backups/`. Nie zmieniaj jednocześnie rejestru w innym procesie. Nie przenoś i nie zastępuj zarejestrowanych filmów; brak źródła zostanie zgłoszony.

Wykrywanie nowych filmów nie oblicza pełnych SHA256 wielogigabajtowych źródeł; zachowuje ich parametry oraz rozmiar/czas modyfikacji. Sumy kontrolne JPG są obliczane podczas ekstrakcji.

### Dostęp do filmów

`data/videos/` może być lokalnym katalogiem lub dowiązaniem. W aktualnym środowisku
wskazuje folder aplikacji OneDrive; dostępność filmu zależy od tej aplikacji.
Porządkowanie kodu nie zmienia źródeł ani ich połączenia z chmurą.

Starszy opis odwoływał się do `00_connect_onedrive.py`, którego nie ma w aktualnym
repozytorium. Nie jest to obecnie dostępne polecenie uruchomieniowe.
Nie usuwaj źródłowych filmów z folderu synchronizowanego, aby zwolnić miejsce.
Metadane, wycięte klatki i etykiety są przechowywane lokalnie, niezależnie od dostępności filmu.

## 3. Podziel nagranie na klatki

Po zapisaniu metadanych uruchom drugi skrypt:

```sh
python pipelines/dane/02_extract_frames.py
```

Skrypt otwiera interfejs Streamlit. W karcie **Nowa ekstrakcja** wybierz jedno lub kilka nagrań, ustaw odstęp między zdjęciami w sekundach i kliknij **Przetwórz**. Lista pokazuje statusy wszystkich nagrań, ale wybierać można tylko nagrania z kompletnymi wymaganymi metadanymi, bez wcześniejszej ekstrakcji. **Odśwież listę** wczytuje aktualny stan po zmianach w etapie 01.

Program najpierw pobiera cały film do pliku tymczasowego i sprawdza jego rozmiar oraz zapisaną sumę SHA-256, jeśli jest dostępna. Dopiero potem otwiera dotychczasowe okno wyboru ROI: prostokąt, wielokąt lub cały kadr. Potrzebne jest wolne miejsce na kopię jednego filmu; kopia jest usuwana po przetworzeniu, także w razie błędu. Dotyczy to zarówno aplikacji OneDrive, jak i źródeł montowanych przez rclone — etap 02 tworzy własną tymczasową kopię niezależnie od cache rclone.

Nagrania są obsługiwane pojedynczo, w kolejności wyboru: pobranie pierwszego filmu → ROI → ekstrakcja → dopiero pobranie następnego. Przy chwilowym błędzie dostępności pliku program ponawia odczyt tego samego nagrania co 2 sekundy i pokazuje komunikat oczekiwania. Po 30 minutach bez nowych danych albo przy innym błędzie zatrzymuje kolejkę; pozostałe nagrania mają status **Nie rozpoczęto**, bez wywoływania ich pobierania.

Osobne paski pokazują kolejkę nagrań, pobieranie oraz ekstrakcję. Pobieranie pokazuje procent odczytanych bajtów, MB / rozmiar filmu, czas i średnią szybkość odczytu. Interfejs odświeża się również podczas blokującego oczekiwania na chmurę. Jeśli OneDrive nie udostępnia bajtów przed ukończeniem własnego pobierania, program pokazuje czas oczekiwania zamiast zgadywanego procentu transferu OneDrive. Po pobraniu pasek pozostaje na 100%, a postęp ekstrakcji pojawia się osobno.

Lista nagrań, odświeżenie listy oraz podgląd zdjęć czytają wyłącznie lokalny rejestr, klatki i oznaczenia. Nie sprawdzają dostępności filmów ani nie otwierają nagrań z ekstrakcją lub oznaczeniami. Uruchomienie przez `python pipelines/dane/02_extract_frames.py` wyłącza również obserwowanie plików przez Streamlit. Przy ręcznym uruchamianiu użyj `python -m streamlit run pipelines/dane/02_extract_frames.py --server.fileWatcherType none`.

Błąd jest widoczny w interfejsie i w podsumowaniu. Istniejące, również przerwane ekstrakcje są zablokowane przed ponownym uruchomieniem w interfejsie. Jawne wznowienie pozostaje dostępne przez `frames.resume_extraction()`.

Karta **Zdjęcia i oznaczenia** pozwala wybrać nagranie z ekstrakcją, zobaczyć liczbę zdjęć, filtrować je według statusu i podejrzeć wybraną klatkę. Status dotyczy lokalnych oznaczeń świń: prawidłowe, niepuste etykiety oznaczają zdjęcie oznaczone; pusta etykieta jest oznaczeniem tylko z potwierdzonym brakiem świń (`reviewed_negative`). Pozostałe zdjęcia trafiają do grupy **Do oznaczenia**, a błędy danych są pokazane osobno. Samo oznaczanie pozostaje w dotychczasowym etapie 04. Podgląd nie zmienia klatek, metadanych ani etykiet.

Powstaje osobny folder:

```text
data/frames/rec_0001/
├── extraction.json
├── rec_0001_F00000000.jpg
├── rec_0001_F00000000.json
├── rec_0001_F00000072.jpg
└── rec_0001_F00000072.json
```

Numery w przykładzie są ilustracją; rzeczywiste wynikają z FPS i wybranego interwału.

**Każdy JSON klatki zawiera:** stabilne ID klatki i nagrania, nazwę JPG, indeks klatki liczony od zera, czas, wymiary, SHA256 JPG, ustawienia ekstrakcji oraz kopię metadanych nagrania, w tym liczbę świń. `pig_count` jest liczbą podaną dla nagrania, a nie liczbą obiektów widocznych na zdjęciu; `visible_pig_count` pozostaje `null` do osobnego ustalenia. Czas jest wyliczany jako numer klatki / nominalny FPS, więc przy filmach ze zmiennym FPS jest przybliżony.

`extraction.json` jest dziennikiem postępu. Przerwane wykonanie można wznowić przez `frames.resume_extraction()` z zapisanymi ustawieniami. Zmienione metadane, źródło lub parametry nie nadpiszą poprzednich wyników. Wznowienie zakończonej ekstrakcji sprawdza istniejące wyniki.

**Metadane klatek są snapshotem z chwili ekstrakcji.** Późniejsza zmiana liczby świń w rejestrze nie przepisuje starych JSON-ów. Jeżeli po ekstrakcji wykryjesz błąd metadanych, zachowaj istniejącą wersję; jawna korekta/wersjonowanie takich snapshotów wymaga osobnego kroku, którego obecnie nie ma. Dlatego uzupełniaj dane przed ekstrakcją.

## 4. Eksportuj nieoznaczone zdjęcia

Uruchom `python pipelines/dane/02_extract_frames.py` lub `python pipelines/anotacje/03_export_ultralytics.py`. Oba otwierają ten sam interfejs z kartą **Eksport do Ultralytics**.

1. Wybierz nagrania albo zaznacz **Wybierz wszystkie nagrania z nieoznaczonymi zdjęciami**. Lista pokazuje liczbę zdjęć do oznaczenia dla ukończonych ekstrakcji.
2. Opcjonalnie wpisz nową nazwę paczki i kliknij **Eksportuj nieoznaczone zdjęcia**.
3. Kliknij **Pobierz ZIP do Ultralytics** i wgraj tę paczkę na platformę.

Eksport obejmuje wyłącznie zdjęcia bez oznaczeń świń. Pomija zdjęcia z poprawnymi, niepustymi etykietami oraz z potwierdzonym brakiem świń. Pusta etykieta bez takiego potwierdzenia oznacza zdjęcie do oznaczenia. Błędne etykiety blokują eksport danego nagrania i wymagają poprawienia. Ponowny eksport nadal nieoznaczonych zdjęć jest możliwy — utworzenie paczki nie oznacza, że zdjęcia zostały już opisane.

```text
data/exports/<nazwa>/
├── images.zip        # wysyłasz na platformę — tylko wybrane JPG
├── manifest.json     # zachowujesz lokalnie do importu
└── metadata/         # metadane wybranych klatek i dzienniki ekstrakcji
```

Program sprawdza kompletność i SHA256 lokalnych zdjęć. Nie nadpisuje istniejących paczek i nie pobiera źródłowych nagrań. Zachowaj cały folder paczki, razem z manifestem i metadanymi.

## 5. Oznacz zdjęcia na Ultralytics

Utwórz dataset detekcji z klasą `0: pig`, wgraj ZIP ze zdjęciami i wykonaj oznaczenia. Zachowaj nazwy zdjęć `rec_…_F….jpg` — są kluczem powiązania z lokalnymi klatkami. Po sprawdzeniu ramek pobierz eksport **NDJSON**. Platforma opisuje ten format w [dokumentacji eksportu datasetów](https://docs.ultralytics.com/platform/data/datasets).

Nie traktuj podziału train/val nadanego na platformie jako zatwierdzonego podziału eksperymentu. Oryginalne JPG, metadane i manifest pozostają lokalnie.

## 6. Importuj oznaczenia do lokalnych etykiet

W tym samym interfejsie otwórz kartę **Import oznaczeń**. Możesz też uruchomić `python pipelines/anotacje/04_import_ultralytics.py`, który otwiera wspólny interfejs.

1. Przeciągnij plik `.ndjson` z Ultralytics Platform albo `.zip` w formacie YOLO z folderem `labels` oraz `data.yaml` / `classes.txt` określającym klasę `0: pig`.
2. Potwierdź, że ramki zostały ręcznie sprawdzone, i kliknij **Importuj oznaczenia**.
3. Sprawdź podsumowanie dodanych oznaczeń, duplikatów, konfliktów i zdjęć bez anotacji. Karta podglądu oraz lista zdjęć do eksportu odświeżają się po imporcie.

Ramki są zapisywane jako `data/frames/<nagranie>/labels/<klatka>.txt`. Import sprawdza nazwy, lokalne klatki i zachowany manifest eksportu. Nie zgaduje powiązań po kolejności zdjęć ani po podobieństwie. Nie pobiera filmów lub zdjęć z linków w NDJSON i nie zastępuje lokalnych JPG.

Identyczne etykiety są pomijane jako duplikaty. Różne istniejące oznaczenia są zgłaszane jako konflikty; importer ich nie nadpisuje. Pusty, niezatwierdzony lokalny TXT może zostać uzupełniony ramkami. Puste adnotacje w pliku importu pozostają nieoznaczone — nie są automatycznie uznawane za potwierdzony brak świń. Potwierdzenie braku świń nadal wykonujesz w lokalnym edytorze.

Oryginał wgranego pliku jest zachowywany w `data/imports/uploads/`, a raport i potwierdzenia importu w `data/imports/ultralytics_*.json`. Przy częściowym imporcie poprawne etykiety zostają zapisane, a pozostałe problemy są opisane w raporcie.

## Uruchamianie interfejsów

Pliki startowe znajdują się w podkatalogach `pipelines/`. Moduły `dane/roi.py` i `anotacje/import_dialog.py` są używane przez interfejsy; nie uruchamia się ich osobno.

| Kolejność | Plik | Jedyna rola |
| --- | --- | --- |
| 1 | `pipelines/dane/01_metadata.py` | Uruchamia Streamlit, wykrywa nowe filmy i pozwala uzupełnić metadane. |
| 2 | `pipelines/dane/02_extract_frames.py` | Wspólny interfejs ekstrakcji, podglądu, eksportu i importu. |
| 3 | `pipelines/anotacje/03_export_ultralytics.py` | Otwiera ten sam interfejs z kartą eksportu. |
| 4 | `pipelines/anotacje/04_import_ultralytics.py` | Otwiera ten sam interfejs z kartą importu. |

Z głównego katalogu projektu, po aktywowaniu `.venv`:

```sh
python pipelines/dane/01_metadata.py
python pipelines/dane/02_extract_frames.py
python pipelines/anotacje/03_export_ultralytics.py
```

Etap 1 służy do metadanych. Ekstrakcja, podgląd zdjęć, eksport i import są dostępne w jednym oknie. Kontrola JPG/JSON jest częścią ekstrakcji, pakowania i importu.

Metadane nagrań pozostają w `data/metadata/recordings.json`, metadane klatek obok JPG w `data/frames/`, a kopie dla paczki w `data/exports/<nazwa>/metadata/`. Kod aplikacji znajduje się w skrypcie etapu 1; folder `data/metadata/` przechowuje dane, nie aplikację.

## Poprzednie dane

Kod dawnych integracji i poprzednie wersje zmienionych plików trafiły do `data/backups/local_workflow_*/`. Stare `data/unlabeled`, `data/labeled`, historyczne rejestry, backupy JSON i baza FiftyOne nie są usuwane. Nowa ścieżka ich nie potrzebuje i nie włącza starych klatek automatycznie do nowych paczek. Dawne instrukcje w `docs/` dotyczą historycznego przepływu; bieżące kroki opisano wyżej.

Dawne skrypty rejestracji, osobnego sprawdzania, treningu oraz launcher z katalogu głównego zostały zarchiwizowane w `data/backups/pipeline_cleanup_*/`. Import zwrotny z Ultralytics jest dostępny w karcie importu; trening pozostaje osobnym etapem. Zachowane pliki `splits/*.json` nie są używane podczas tych trzech etapów.
