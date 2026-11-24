# detect_pigs — nagrania → metadane → JPG/JSON → Ultralytics Platform

Projekt przygotowuje lokalnie klatki do ręcznego oznaczania na [Ultralytics Platform](https://platform.ultralytics.com/home). Ten proces nie korzysta z FiftyOne ani Label Studio. Nie wymaga modelu i niczego sam nie wysyła.

## Zbiory, trening i porównanie modeli

Uruchom `python pipelines/podzial_danych_treningowych.py` (lub Run w PyCharm).
Edytor kafelkowy wymaga Streamlit >= 1.66, dostępnego w środowisku projektu.

Zapisane zbiory początkowe, wersja 1:

| Zbiór | Nagrania train / val / test | Klatki łącznie |
|---|---|---|
| `jasne_v1` | 11 / 2 / 2 | 462 |
| `mieszane_v1` | 15 / 4 / 4 | 618 |
| `ciemne_test_v1` | 0 / 0 / 2 | 45 |

Jasny test to `rec_0019`, `rec_0023`; ciemny test to `rec_0020`, `rec_0024`.
Wspólny ciemny test jest wyłączony z obu treningów i ich walidacji. Słabe
światło rozpoznajemy po wpisie „Słabe oświetlenie” w opisie metadanych.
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

Następnie uruchom `pipelines/01_metadata.py` przyciskiem **Run** w PyCharm lub:

```sh
python pipelines/01_metadata.py
```

Alternatywa: `python -m streamlit run pipelines/01_metadata.py`.

## 2. Wrzuć filmy i uzupełnij braki

1. Przy połączeniu przez rclone dodaj oryginalne nagrania do folderu `wideo_rozpoznawanie_swin` w OneDrive (przez stronę lub aplikację OneDrive). `data/videos/` jest wtedy tylko do odczytu. W trybie lokalnym skopiuj filmy do `data/videos/`. Obsługiwane rozszerzenia: MP4, MOV, AVI, MKV, M4V, WEBM; odczyt zależy od kodeka dostępnego w OpenCV.
2. Otwórz interfejs i kliknij **Wczytaj nowe nagrania / odśwież**. Powtórz po dodaniu kolejnych filmów.
3. Program nadaje stabilne ID `rec_0001` itd. i odczytuje nagłówki techniczne. Nie zgaduje daty, lokalizacji, kamery ani liczby świń z nazwy pliku.
4. Grupy **Do uzupełnienia**, **Uzupełnione** i **Wszystkie** pokazują liczniki, zapisane pola oraz braki. Wybierz nagranie, wpisz znane metadane i kliknij **Zapisz metadane z backupem**. Po uzupełnieniu wymaganych pól nagranie przechodzi do grupy **Uzupełnione**.
5. Puste pole to `null`; liczba `0` oznacza potwierdzone zero świń. Pole opisu jest opcjonalne. Wymagane pola ustawiono w `configs/settings.py`.

Rejestr to `data/metadata/recordings.json`. Zapis zachowuje poprzednią wersję w `data/backups/`. Nie zmieniaj jednocześnie rejestru w innym procesie. Nie przenoś i nie zastępuj zarejestrowanych filmów; brak źródła zostanie zgłoszony.

Wykrywanie nowych filmów nie oblicza pełnych SHA256 wielogigabajtowych źródeł; zachowuje ich parametry oraz rozmiar/czas modyfikacji. Sumy kontrolne JPG są obliczane podczas ekstrakcji.

### OneDrive przez rclone — bez lokalnej kopii filmu

Skrypt `pipelines/00_connect_onedrive.py` montuje wyłącznie folder źródeł przez `rclone nfsmount` z `--read-only --vfs-cache-mode off`. Film jest odczytywany przez sieć do buforów pamięci, bez pliku cache na dysku. Metadane, JPG, adnotacje i wyniki pozostają lokalnie. Do dostępu potrzebny jest Internet; pełna ekstrakcja odczytuje cały film i może przesłać większość jego zawartości. Źródła otwierają również odczyt nagłówków w etapie 01, selektor ROI oraz notebooki predykcji i śledzenia.

W tym środowisku oficjalny rclone 1.76.0 dla Apple Silicon znajduje się w `.tools/rclone`. Ten katalog nie jest wersjonowany. Na innym komputerze zainstaluj [oficjalny rclone dla macOS](https://rclone.org/install/#macos-installation) obsługujący `nfsmount`, umieszczając plik wykonywalny w `.tools/rclone` lub w PATH. [Opis montowania](https://rclone.org/commands/rclone_nfsmount/).

Pierwsze uruchomienie, w terminalu PyCharm w katalogu projektu:

```sh
python pipelines/00_connect_onedrive.py configure
```

W kreatorze wybierz nowe połączenie (`n`), nazwij je **onedrive_pigs**, a w polu `Storage` wpisz dokładnie **onedrive** (Microsoft OneDrive). **opendrive** to inna usługa. Pola identyfikatora i sekretu własnej aplikacji pozostaw domyślne. Zaloguj się w przeglądarce na konto uczelniane, wybierz właściwy OneDrive zawierający folder `wideo_rozpoznawanie_swin`, zatwierdź konfigurację i zakończ kreator (`q`). Skrypt prosi o uprawnienia odczytu. Dane logowania trafiają wyłącznie do ignorowanego przez Git `data/cloud_access/rclone.conf`, w katalogu dostępnym dla właściciela. Przed montowaniem sprawdzane są nazwa i typ połączenia; niezgodność nie zmienia dotychczasowej ścieżki filmów.

Następnie uruchom przez Run lub w terminalu:

```sh
python pipelines/00_connect_onedrive.py
```

Skrypt sprawdza dostępność i rozmiary zarejestrowanych źródeł, po czym atomowo przełącza dowiązanie `data/videos` na `data/cloud_videos`. Nie otwiera treści filmów podczas podłączania. Brak lub niezgodny rozmiar źródła zatrzyma przełączenie; skrypt nie czeka na synchronizację wszystkich plików. Poprzedni cel dowiązania zachowuje w `data/cloud_access/previous_video_link.txt`. Nie zmienia ID, rejestru ani historycznych JSON-ów. Po restarcie komputera uruchom połączenie ponownie. Błąd montowania jest opisany w `data/cloud_access/mount.log`.

Odłączenie po zakończeniu pracy:

```sh
python pipelines/00_connect_onedrive.py disconnect
```

Nie ma automatycznego powrotu do aplikacji OneDrive po odłączeniu rclone: odczyt źródeł zgłosi brak połączenia. Lokalne metadane i klatki pozostają dostępne. Przed pierwszym poprawnym podłączeniem rclone dotychczasowe dowiązanie nadal korzysta z aplikacji OneDrive, która może pobierać film na dysk. Wcześniejsze kopie pobrane przez tę aplikację nie są usuwane przez rclone; aby zwolnić ich miejsce, użyj **Zwolnij miejsce** w oryginalnym folderze OneDrive w Finderze. Nie usuwaj filmów — usunięcie w folderze synchronizowanym usuwa je również z chmury.

Powiązanie to `recording_id → filepath → źródło`; klatki dodatkowo zawierają ID nagrania i historyczną kopię jego metadanych. Przy zmianie fizycznej lokalizacji zachowujemy `data/videos` i nazwy plików. Montowanie toleruje różnicę `.mp4`/`.MP4`. Jeśli czas modyfikacji różni się od zapisanego, ekstrakcja dopuszcza źródło wyłącznie po sprawdzeniu zgodnego rozmiaru i zapisanej sumy SHA-256. Odczyt do obliczenia sumy jest strumieniowy, bez zapisu filmu, ale może potrwać. Brak sumy lub różna zawartość zatrzymuje operację. Historycznych snapshotów ani sygnatur nie przepisujemy.

Ręczne sprawdzenie po zalogowaniu (bez uruchamiania treningu/predykcji):

1. Podłącz źródła, otwórz etap 01 i dwukrotnie odśwież listę. Istniejące nagrania powinny zachować ID i metadane, bez duplikatów.
2. Dodaj nowy film w OneDrive, odśwież etap 01 i uzupełnij metadane. Sprawdź przejście do grupy **Uzupełnione** oraz ponowne odświeżenie bez nowego ID dla tego samego pliku.
3. W etapie 02 wybierz nowe nagranie bez istniejących klatek i ustaw interwał. Kliknij **Przetwórz**. Po pobraniu filmu wybierz ROI. Wyniki trafią do `data/frames/<ID>/`.
4. Odłącz źródła. Metadane oraz wcześniej zapisane zdjęcia powinny być dostępne lokalnie; próba otwarcia źródła powinna wymagać ponownego połączenia. Rclone nie tworzy dyskowego cache filmu.

## 3. Podziel nagranie na klatki

Po zapisaniu metadanych uruchom drugi skrypt:

```sh
python pipelines/02_extract_frames.py
```

Skrypt otwiera interfejs Streamlit. W karcie **Nowa ekstrakcja** wybierz jedno lub kilka nagrań, ustaw odstęp między zdjęciami w sekundach i kliknij **Przetwórz**. Lista pokazuje statusy wszystkich nagrań, ale wybierać można tylko nagrania z kompletnymi wymaganymi metadanymi, bez wcześniejszej ekstrakcji. **Odśwież listę** wczytuje aktualny stan po zmianach w etapie 01.

Program najpierw pobiera cały film do pliku tymczasowego i sprawdza jego rozmiar oraz zapisaną sumę SHA-256, jeśli jest dostępna. Dopiero potem otwiera dotychczasowe okno wyboru ROI: prostokąt, wielokąt lub cały kadr. Potrzebne jest wolne miejsce na kopię jednego filmu; kopia jest usuwana po przetworzeniu, także w razie błędu. Dotyczy to zarówno aplikacji OneDrive, jak i źródeł montowanych przez rclone — etap 02 tworzy własną tymczasową kopię niezależnie od cache rclone.

Nagrania są obsługiwane pojedynczo, w kolejności wyboru: pobranie pierwszego filmu → ROI → ekstrakcja → dopiero pobranie następnego. Przy chwilowym błędzie dostępności pliku program ponawia odczyt tego samego nagrania co 2 sekundy i pokazuje komunikat oczekiwania. Po 30 minutach bez nowych danych albo przy innym błędzie zatrzymuje kolejkę; pozostałe nagrania mają status **Nie rozpoczęto**, bez wywoływania ich pobierania.

Osobne paski pokazują kolejkę nagrań, pobieranie oraz ekstrakcję. Pobieranie pokazuje procent odczytanych bajtów, MB / rozmiar filmu, czas i średnią szybkość odczytu. Interfejs odświeża się również podczas blokującego oczekiwania na chmurę. Jeśli OneDrive nie udostępnia bajtów przed ukończeniem własnego pobierania, program pokazuje czas oczekiwania zamiast zgadywanego procentu transferu OneDrive. Po pobraniu pasek pozostaje na 100%, a postęp ekstrakcji pojawia się osobno.

Lista nagrań, odświeżenie listy oraz podgląd zdjęć czytają wyłącznie lokalny rejestr, klatki i oznaczenia. Nie sprawdzają dostępności filmów ani nie otwierają nagrań z ekstrakcją lub oznaczeniami. Uruchomienie przez `python pipelines/02_extract_frames.py` wyłącza również obserwowanie plików przez Streamlit. Przy ręcznym uruchamianiu użyj `python -m streamlit run pipelines/02_extract_frames.py --server.fileWatcherType none`.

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

Uruchom `python pipelines/02_extract_frames.py` lub `python pipelines/03_export_ultralytics.py`. Oba otwierają ten sam interfejs z kartą **Eksport do Ultralytics**.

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

W tym samym interfejsie otwórz kartę **Import oznaczeń**. Możesz też uruchomić `python pipelines/04_import_ultralytics.py`, który otwiera wspólny interfejs.

1. Przeciągnij plik `.ndjson` z Ultralytics Platform albo `.zip` w formacie YOLO z folderem `labels` oraz `data.yaml` / `classes.txt` określającym klasę `0: pig`.
2. Potwierdź, że ramki zostały ręcznie sprawdzone, i kliknij **Importuj oznaczenia**.
3. Sprawdź podsumowanie dodanych oznaczeń, duplikatów, konfliktów i zdjęć bez anotacji. Karta podglądu oraz lista zdjęć do eksportu odświeżają się po imporcie.

Ramki są zapisywane jako `data/frames/<nagranie>/labels/<klatka>.txt`. Import sprawdza nazwy, lokalne klatki i zachowany manifest eksportu. Nie zgaduje powiązań po kolejności zdjęć ani po podobieństwie. Nie pobiera filmów lub zdjęć z linków w NDJSON i nie zastępuje lokalnych JPG.

Identyczne etykiety są pomijane jako duplikaty. Różne istniejące oznaczenia są zgłaszane jako konflikty; importer ich nie nadpisuje. Pusty, niezatwierdzony lokalny TXT może zostać uzupełniony ramkami. Puste adnotacje w pliku importu pozostają nieoznaczone — nie są automatycznie uznawane za potwierdzony brak świń. Potwierdzenie braku świń nadal wykonujesz w lokalnym edytorze.

Oryginał wgranego pliku jest zachowywany w `data/imports/uploads/`, a raport i potwierdzenia importu w `data/imports/ultralytics_*.json`. Przy częściowym imporcie poprawne etykiety zostają zapisane, a pozostałe problemy są opisane w raporcie.

## Uruchamianie interfejsów

Wszystkie pliki startowe znajdują się w `pipelines/`. Pozostałe pliki Python w tym folderze są wspólną logiką i nie uruchamia się ich osobno.

| Kolejność | Plik | Jedyna rola |
| --- | --- | --- |
| 1 | `pipelines/01_metadata.py` | Uruchamia Streamlit, wykrywa nowe filmy i pozwala uzupełnić metadane. |
| 2 | `pipelines/02_extract_frames.py` | Wspólny interfejs ekstrakcji, podglądu, eksportu i importu. |
| 3 | `pipelines/03_export_ultralytics.py` | Otwiera ten sam interfejs z kartą eksportu. |
| 4 | `pipelines/04_import_ultralytics.py` | Otwiera ten sam interfejs z kartą importu. |

Z głównego katalogu projektu, po aktywowaniu `.venv`:

```sh
python pipelines/01_metadata.py
python pipelines/02_extract_frames.py
python pipelines/03_export_ultralytics.py
```

Etap 1 służy do metadanych. Ekstrakcja, podgląd zdjęć, eksport i import są dostępne w jednym oknie. Kontrola JPG/JSON jest częścią ekstrakcji, pakowania i importu.

Metadane nagrań pozostają w `data/metadata/recordings.json`, metadane klatek obok JPG w `data/frames/`, a kopie dla paczki w `data/exports/<nazwa>/metadata/`. Kod aplikacji znajduje się w skrypcie etapu 1; folder `data/metadata/` przechowuje dane, nie aplikację.

## Poprzednie dane

Kod dawnych integracji i poprzednie wersje zmienionych plików trafiły do `data/backups/local_workflow_*/`. Stare `data/unlabeled`, `data/labeled`, historyczne rejestry, backupy JSON i baza FiftyOne nie są usuwane. Nowa ścieżka ich nie potrzebuje i nie włącza starych klatek automatycznie do nowych paczek. Dawne instrukcje w `docs/` dotyczą historycznego przepływu; bieżące kroki opisano wyżej.

Dawne skrypty rejestracji, osobnego sprawdzania, treningu oraz launcher z katalogu głównego zostały zarchiwizowane w `data/backups/pipeline_cleanup_*/`. Import zwrotny z Ultralytics jest dostępny w karcie importu; trening pozostaje osobnym etapem. Zachowane pliki `splits/*.json` nie są używane podczas tych trzech etapów.
