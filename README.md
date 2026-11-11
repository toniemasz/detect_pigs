# detect_pigs — nagrania → metadane → JPG/JSON → Ultralytics Platform

Projekt przygotowuje lokalnie klatki do ręcznego oznaczania na [Ultralytics Platform](https://platform.ultralytics.com/home). Ten proces nie korzysta z FiftyOne ani Label Studio. Nie wymaga modelu i niczego sam nie wysyła.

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
3. W etapie 02 ustaw ID tego nowego nagrania bez istniejących klatek. Sprawdź licznik filmów, klatek, zapisanych JPG i pasek postępu. Wyniki powinny trafić do `data/frames/<ID>/`.
4. Odłącz źródła. Metadane oraz wcześniej zapisane zdjęcia powinny być dostępne lokalnie; próba otwarcia źródła powinna wymagać ponownego połączenia. Rclone nie tworzy dyskowego cache filmu.

## 3. Podziel nagranie na klatki

Po zapisaniu metadanych uruchom drugi skrypt:

```sh
python pipelines/02_extract_frames.py
```

W `pipelines/02_extract_frames.py` ustaw `RECORDING_IDS` na ID wybranych nagrań oraz `INTERVAL_SECONDS` na odstęp między klatkami, a następnie kliknij Run w PyCharm.

W oknie wyboru ROI zaznacz prostokąt, wielokąt lub cały kadr. Brak wymaganych metadanych zatrzymuje ekstrakcję. Istniejący folder klatek wymaga jawnego wznowienia przez `frames.resume_extraction()`; przykłady są na końcu skryptu.

Konsola pokazuje numer filmu w kolejce i liczbę pozostałych filmów. Podczas ekstrakcji pasek przedstawia odczytane klatki źródła, ich łączną liczbę, liczbę pozostałych klatek oraz zapisane JPG. JPG jest mniej niż klatek źródła, ponieważ są wybierane według `INTERVAL_SECONDS`. Osobne komunikaty opisują otwieranie źródła, ewentualną weryfikację SHA-256 i sprawdzanie zapisanych zdjęć.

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

## 4. Utwórz paczkę do oznaczania

Uruchom trzeci skrypt dla wybranych ukończonych nagrań:

```sh
python pipelines/03_export_ultralytics.py --name kojce_v1 --recordings rec_0001 rec_0002
```

W PyCharm otwórz `pipelines/03_export_ultralytics.py` i ustaw **Parameters** na `--name kojce_v1 --recordings rec_0001 rec_0002`. Użyj własnych ID i nowej nazwy paczki.

```text
data/exports/kojce_v1/
├── images.zip        # wysyłasz na platformę — tylko JPG
├── manifest.json     # zachowujesz lokalnie — wszystkie powiązania
└── metadata/         # zachowujesz lokalnie — JSON-y klatek i ekstrakcji
```

Program sprawdza kompletność i SHA256 zdjęć przed spakowaniem. Nie tworzy pustych etykiet YOLO, ponieważ zdjęcia nie są jeszcze oznaczone. Nie nadpisuje paczki o istniejącej nazwie. Manifest wymienia także grupy klatek o identycznej zawartości — deduplikacja na platformie może wymagać późniejszego ręcznego rozstrzygnięcia ich powiązań.

Zrób kopię całego folderu paczki na innym dysku, razem z oryginalnymi nagraniami i rejestrem. `data/` jest ignorowany przez Git.

## 5. Ręcznie wyślij do Ultralytics

1. Otwórz Ultralytics Platform; przejdź do **Annotate → New Dataset**.
2. Wybierz zadanie detekcji i utwórz dataset z klasą `pig`, zgodnie z interfejsem platformy.
3. Wyślij przygotowany `images.zip` jako nieoznaczone zdjęcia. Nie wysyłaj lokalnego `manifest.json` jako anotacji.
4. Sprawdź po przetworzeniu liczbę zdjęć i dostępność ich oryginalnych nazw. Nie zmieniaj nazw zdjęć ręcznie.
5. Oznaczaj zdjęcia w narzędziu Ultralytics. Ten etap wykonujesz samodzielnie.

Platforma obsługuje surowe zdjęcia/archiwa i może normalizować obrazy oraz automatycznie zmieniać przydziały train/val. Nie traktuj przydziałów utworzonych przy uploadzie jako zatwierdzonego eksperymentalnego podziału nagrań. Szczegóły: [oficjalna dokumentacja datasetów](https://docs.ultralytics.com/platform/data/datasets).

**Na tym kończy się obecne wdrożenie.** Automatyczny import oznaczonego eksportu i trening nie są częścią tego etapu.

## 6. Jak później zachować metadane przy eksporcie

- Zostaw lokalnie wszystkie JPG/JSON, `manifest.json` i `metadata/`. Nie zakładaj, że platforma przechowa i zwróci własne pliki JSON.
- Nazwa `rec_0001_F00000072.jpg` jest podstawowym kluczem powiązania; etykieta YOLO powinna mieć ten sam rdzeń nazwy. Sam TXT YOLO przechowuje klasy i współrzędne, nie metadane nagrania.
- Po oznaczaniu pobierz także **wersjonowany snapshot NDJSON** datasetu. Aktualna dokumentacja platformy opisuje w nim m.in. pola `file`, adnotacje, podział i opcjonalne metadane. Zachowaj go obok lokalnego manifestu; nie opieraj archiwum wyłącznie na podpisanych adresach URL zdjęć.
- Platforma może ponownie kodować JPG. **SHA256 pobranego obrazu może się różnić od lokalnego mimo tej samej klatki.** Lokalny hash służy do kontroli oryginału, a nie jako jedyny klucz późniejszego łączenia.
- Przyszły importer powinien łączyć po stabilnej nazwie/ID z manifestu i sprawdzać relację 1:1, brakujące/nieznane nazwy, duplikaty oraz zgodność par zdjęcie–etykieta. Przy zmienionych nazwach potrzebna jest jawna mapa: ID obrazu na platformie → lokalny frame_id, potwierdzona na małym eksporcie. Nie łącz po kolejności plików ani samym podobieństwie obrazu.
- Zrób najpierw próbę z kilkoma klatkami: upload → oznaczenie → eksport. Potwierdź, że pole oryginalnej nazwy pozwala wrócić do lokalnego `frame_id`. Pełną partię eksportuj dopiero po sprawdzeniu tej relacji.
- Pliki zwrócone zapisuj w nowym folderze, np. `data/imports/kojce_v1/`. Nie nadpisuj nimi lokalnych JPG ani JSON-ów. Jeżeli zmienił się rozmiar obrazu, przyszły importer musi uwzględnić układ współrzędnych etykiet.

Źródło informacji o ponownym kodowaniu, nazwach i NDJSON: [dokumentacja Ultralytics Platform](https://docs.ultralytics.com/platform/data/datasets). Mechanizm automatycznego ponownego łączenia nie został jeszcze wdrożony ani sprawdzony na rzeczywistym eksporcie konta użytkownika.

## Trzy skrypty — kolejność uruchamiania

Wszystkie pliki startowe znajdują się w `pipelines/`. Pozostałe pliki Python w tym folderze są wspólną logiką i nie uruchamia się ich osobno.

| Kolejność | Plik | Jedyna rola |
| --- | --- | --- |
| 1 | `pipelines/01_metadata.py` | Uruchamia Streamlit, wykrywa nowe filmy i pozwala uzupełnić metadane. |
| 2 | `pipelines/02_extract_frames.py` | Z wybranego filmu tworzy JPG, JSON-y i dziennik ekstrakcji. |
| 3 | `pipelines/03_export_ultralytics.py` | Sprawdza klatki i tworzy paczkę do ręcznego wysłania. |

Z głównego katalogu projektu, po aktywowaniu `.venv`:

```sh
python pipelines/01_metadata.py
python pipelines/02_extract_frames.py --recording rec_0001 --interval-seconds 3
python pipelines/03_export_ultralytics.py --name kojce_v1 --recordings rec_0001 rec_0002
```

Etap 1 nie wyciąga klatek i nie tworzy paczek. Etap 2 wymaga ID nagrania; etap 3 wymaga nazwy paczki i ID nagrań. Kontrola JPG/JSON jest częścią ekstrakcji i pakowania — nie ma osobnego obowiązkowego kroku sprawdzania.

Metadane nagrań pozostają w `data/metadata/recordings.json`, metadane klatek obok JPG w `data/frames/`, a kopie dla paczki w `data/exports/<nazwa>/metadata/`. Kod aplikacji znajduje się w skrypcie etapu 1; folder `data/metadata/` przechowuje dane, nie aplikację.

## Poprzednie dane

Kod dawnych integracji i poprzednie wersje zmienionych plików trafiły do `data/backups/local_workflow_*/`. Stare `data/unlabeled`, `data/labeled`, historyczne rejestry, backupy JSON i baza FiftyOne nie są usuwane. Nowa ścieżka ich nie potrzebuje i nie włącza starych klatek automatycznie do nowych paczek. Dawne instrukcje w `docs/` dotyczą historycznego przepływu; bieżące kroki opisano wyżej.

Dawne skrypty rejestracji, osobnego sprawdzania, treningu oraz launcher z katalogu głównego zostały zarchiwizowane w `data/backups/pipeline_cleanup_*/`. Trening i import zwrotny z Ultralytics są poza obecnym procesem. Zachowane pliki `splits/*.json` nie są używane podczas tych trzech etapów.
