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

1. Skopiuj oryginalne nagrania do `data/videos/`. Obsługiwane rozszerzenia: MP4, MOV, AVI, MKV, M4V, WEBM; odczyt zależy od kodeka dostępnego w OpenCV.
2. Otwórz interfejs. Przy starcie wykryje nowe filmy; po dodaniu następnych kliknij **Wczytaj nowe nagrania / odśwież**.
3. Program nadaje stabilne ID `rec_0001` itd. i odczytuje nagłówki techniczne. Nie zgaduje daty, lokalizacji, kamery ani liczby świń z nazwy pliku.
4. Widok **Tylko nagrania z brakami** pokazuje, co trzeba uzupełnić. Wybierz nagranie, wpisz znane metadane i kliknij **Zapisz metadane z backupem**.
5. Puste pole to `null`; liczba `0` oznacza potwierdzone zero świń. Pole opisu jest opcjonalne. Wymagane pola ustawiono w `configs/settings.py`.

Rejestr to `data/metadata/recordings.json`. Zapis zachowuje poprzednią wersję w `data/backups/`. Nie zmieniaj jednocześnie rejestru w innym procesie. Nie przenoś i nie zastępuj zarejestrowanych filmów; brak źródła zostanie zgłoszony.

Wykrywanie nowych filmów nie oblicza pełnych SHA256 wielogigabajtowych źródeł; zachowuje ich parametry oraz rozmiar/czas modyfikacji. Sumy kontrolne JPG są obliczane podczas ekstrakcji.

## 3. Podziel nagranie na klatki

Po zapisaniu metadanych uruchom drugi skrypt:

```sh
python pipelines/02_extract_frames.py --recording rec_0001 --interval-seconds 3
```

`rec_0001` zastąp ID wybranego nagrania. W PyCharm otwórz `pipelines/02_extract_frames.py`, ustaw w konfiguracji Run pole **Parameters** na `--recording rec_0001 --interval-seconds 3`, a następnie kliknij Run.

Domyślnie zapisywany jest cały kadr, a brak wymaganych metadanych zatrzymuje ekstrakcję. `--allow-missing` jawnie dopuszcza zachowanie braków jako `null`; `--use-saved-roi` włącza stare zapisane ROI/maskę. Skrypt nie otwiera nowego selektora obszaru.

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

`extraction.json` jest dziennikiem postępu. Przerwane wykonanie można ponowić z takimi samymi ustawieniami. Zmienione metadane, źródło lub parametry nie nadpiszą poprzednich wyników. Zakończona ekstrakcja jest sprawdzana i używana ponownie.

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
