# Pipeline'y

Każdy numerowany plik to krótki przykład wywołania funkcji. Można edytować go
bezpośrednio i uruchamiać w PyCharm lub importować funkcje z `pipelines`.
Parametry katalogów i nazwy zbiorów są w `configs/settings.py`.

## 01 — dodanie nagrania

`add_video(path, date, building, pen, camera, farm="", camera_position="",
recording_type="pen", description="", pig_count=None)`.

Podaj datę ISO `YYYY-MM-DD`. Wypełnij gospodarstwo, pozycję i rodzaj nagrania
według potrzeb (np. `pen` lub `corridor`). `pen` może oznaczać kojec lub korytarz.
Funkcja odczytuje FPS, rozmiar obrazu, liczbę klatek i czas. SHA-256 zawartości
zapobiega ponownemu importowi także po zmianie nazwy pliku. Hash czyta film tylko
przy jawnym dodawaniu; Codex nie musi go analizować podczas pracy nad kodem.
Metadane są zapisywane atomowo do jednego pliku `data/recordings.json`.
Powtórzony import zwraca wcześniejsze ID i nie zmienia zapisanych metadanych.
Kolejne ID to `REC_0001`, `REC_0002` itd. Rejestracja nie przenosi źródła.

## 02 — klatki

`extract_frames(recording_id=None, interval_seconds=3, roi=None)` w `pipelines/video.py`.

Cała obsługa kolejki i przypisania ROI jest w tej funkcji. Wywołanie bez ID
samodzielnie wykrywa oczekujące nagrania, wypisuje listę i przetwarza je kolejno:

```python
from pipelines.video import extract_frames
extract_frames(interval_seconds=3)
```

Dla każdego nagrania używa jego zapisanego ROI, a gdy go brakuje, otwiera okno
z przykładową klatką do zaznaczenia. Wywołanie `extract_frames("REC_0001")`
ogranicza pracę do jednego filmu. Skrypt 02 nie jest wymagany do tej obsługi.

Numery oryginalnych klatek są **liczone od zera**. Sekwencyjne dekodowanie OpenCV
zachowuje numerację; `grab` pomija konwersję klatek nieprzeznaczonych do zapisu.
Powtórne uruchomienie nie dodaje duplikatów; brakujący plik istniejącego rekordu
jest odtwarzany. Inny interwał może dodać kolejne klatki, bez usuwania poprzednich.
Jeśli nagranie ma już zapisane `extraction_roi`, funkcja korzysta z niego bez pytania.
W przeciwnym razie otwiera pierwszą klatkę filmu w oknie OpenCV z przyciskami:
przeciągnij myszą i kliknij **Zatwierdź** (Enter/Spacja). Poza zaznaczeniem obraz
jest przyciemniony. **Cały kadr** (`F`) zatwierdza pełny obszar nagrania bez kadrowania.
**Od nowa** (`R`) czyści wybór, a Esc lub `C` anuluje i zatrzymuje przetwarzanie.
Podgląd mieści się w 960 × 540 pikselach; ROI zapisuje się w oryginalnych pikselach.
Film jest odczytywany tylko raz, a podgląd przygotowywany przed interakcją.
Obsługa myszy tylko aktualizuje stan; rysowanie następuje po zmianie zaznaczenia,
maksymalnie około 30 razy na sekundę. Nie przeliczamy kadru 4K podczas przeciągania.

### Nieregularny obszar (wielokąt)

Przycisk **Wielokąt / Prostokąt** lub `P` przełącza tryb. W trybie wielokąta klikaj
narożniki po obwodzie (minimum 3). Punkty są ponumerowane. PPM lub Backspace cofa
ostatni punkt, `R` czyści punkty, a Enter zatwierdza. Nie zamykaj kształtu ponownym
kliknięciem pierwszego punktu; zamknięcie następuje automatycznie.
Kształty wklęsłe są obsługiwane, przecinające się krawędzie są odrzucane.
Przycisk **Cały kadr** działa także w tym trybie.

W JSON zapisujemy `extraction_polygon` jako listę `[x, y]` w pikselach oryginału.
`extraction_roi` jest wtedy prostokątem obejmującym te punkty. Zdjęcie wycinamy do
tego prostokąta, a piksele poza wielokątem zaczerniamy maską OpenCV. Maska jest
przygotowana raz, a następnie stosowana do każdej zapisywanej klatki. Ponowne
uruchomienie używa zapisanych punktów bez pytania.

To maska obszaru analizy, nie anotacja segmentacyjna świń. YOLO i Label Studio
nadal otrzymują prostokątne zdjęcia, a TXT zawiera ramki detekcji w układzie
wyciętego zdjęcia. Maska jest stała w obrazie, dlatego ten wybór zakłada nieruchomą
kamerę. Nie zmieniaj wielokąta przy istniejących klatkach i etykietach.
Z kodu można wybrać kształt przez
`extract_frames("REC_0001", roi={"polygon": [[10, 10], [400, 10], [200, 300]]})`
przed pierwszą ekstrakcją.

W kodzie Python można nadal podać jawne `roi=(x, y, width, height)` w pikselach filmu.
Zapisane ROI jest stałe, żeby nie zmieniać geometrii istniejących anotacji.

Uruchomienie skryptu 02 bez argumentów pokazuje kolejkę i pyta o ID lub `all`.
Możesz też użyć jednej z komend:

```sh
python pipelines/02_extract_frames.py --list
python pipelines/02_extract_frames.py --recording-id REC_0001
python pipelines/02_extract_frames.py --all --interval-seconds 3
```

`--all` przetwarza wszystkie oczekujące nagrania kolejno. Przy każdym bez ROI
czeka na ręczne zaznaczenie; dla pozostałych używa zapisanego obszaru.
`pending_recordings()` zwraca tę samą kolejkę w Pythonie,
a `extract_all_pending(interval_seconds=3)` jest zgodnym ze starszym kodem aliasem
wywołania `extract_frames(interval_seconds=3)`.
Pole `extraction_completed=True` powstaje dopiero po zakończeniu całego filmu.
Przerwanie/błąd pozostawia go w kolejce; wznowienie pomija zapisane już klatki.
Nagrania z poprzedniej wersji bez znacznika zakończenia pojawią się w kolejce raz:
ponowny przebieg uzupełni znacznik bez duplikowania klatek i użyje zapisanego ROI.
Jawne `--recording-id` pozwala ponownie przetworzyć także ukończone nagranie.
Lista nie otwiera filmów i nie skanuje zdjęć.
Prostokąty YOLO odnoszą się do **wykadrowanego zdjęcia**. ROI pozostaje w rekordzie filmu.

Czas to `frame_number / FPS`, a długość to liczba klatek / FPS. Jest to założenie
stałego FPS (CFR). Dla nagrań o zmiennym FPS (VFR) czasy są przybliżone; przed
importem przygotuj osobny film CFR i traktuj go jako rejestrowane źródło.
Źródeł już zarejestrowanych nie zastępuj innymi plikami.

## 03 — predykcje

`predict(model_path="models/best.pt", confidence=0.25, device="cpu", overwrite=False)`.

Wymagany jest istniejący model detekcji z klasą `pig`. Zwykłe wagi COCO nie mają
klasy świń. Nie pobieramy modelu ani nie trenujemy go automatycznie. Ultralytics
wykonuje inferencję, a `fiftyone.utils.ultralytics.to_detections` konwersję wyników.
Bez `overwrite` predykcje trafiają tylko do `predictions` klatek `unlabeled`
bez wcześniejszego wyniku. `overwrite=True` przelicza wszystkie klatki w `pigs_frames`,
również `in_label_studio` i `approved`, nadpisując tylko `predictions` i `prediction_model`.
Statusy i zatwierdzone `ground_truth` pozostają bez zmian. Pusta lista detekcji też jest wynikiem.
Zwracana liczba to liczba przeliczonych zdjęć, nie liczba wykrytych świń.
Predykcje są zapisane w trwałym zbiorze FiftyOne, nie w TXT ani w nowym folderze zdjęć.
Wykonaj predykcje przed wysłaniem do Label Studio; istniejące zadania nie otrzymują
automatycznie nowych propozycji, żeby nie nadpisywać pracy człowieka.

## 04 — wysłanie do Label Studio

`send_to_label_studio()` wymaga projektu Community Edition z XML z `configs/`
i zmiennych środowiskowych opisanych w README. Serwer i pipeline muszą widzieć
te same pliki `data`. Nie dodawaj osobnego automatycznego importu zdjęć ze storage:
pipeline tworzy kompletne zadania sam, przez oficjalne REST API.

Zadanie ma `frame_id`, `fiftyone_id`, URL obrazu oraz opcjonalne `predictions`.
Import idzie partiami po 100 zadań. Ponowne uruchomienie odczytuje istniejące zadania,
pomija wysłane klatki i odtwarza ID zadania po przerwanym wcześniejszym uruchomieniu.
Nie uruchamiaj równoległych importów. Obsługiwany jest synchroniczny import Community
Edition; inne edycje mogą wymagać dodatkowej obsługi importów asynchronicznych.

## 05 — zgoda i synchronizacja

W edytorze popraw prostokąty. Wybierz `approved` po sprawdzeniu całego zdjęcia
i naciśnij Submit/Update. Gdy wynik nie jest gotowy, wybierz `needs_work`.
To prosta zgoda osoby oznaczającej, nie system ról recenzentów Enterprise.

`sync_labels()` pobiera zadania stronicami. Dla każdego wybiera najnowszą zapisaną
anotację według `updated_at` i ID. Nie używa predykcji ani szkiców. Wymaga zgody
w tej samej wersji anotacji. Skip/anulowanie najnowszej wersji oznacza brak zgody.
Klasa musi być `pig`, geometria musi mieścić się w obrazie, bez obrotu.
Błędne dane zatrzymują przebieg, zamiast tworzyć częściowo poprawną etykietę zdjęcia.
Wcześniej zsynchronizowane zdjęcia innych zadań mogą już być zapisane; ponów przebieg
po poprawieniu przyczyny. Nie jest to transakcja całego zbioru.

Dla zgody zapisuje kopię JPEG i `.txt` YOLO oraz pole `ground_truth`, status
`approved` i hash eksportu. Hash i sprawdzenie plików pozwalają pominąć niezmieniony
wynik lub odtworzyć uszkodzony eksport. Brak świń daje pustą etykietę, nie brak pliku.
Zmiana etykiety tworzy najpierw kopię poprzedniej w `data/backups/labels/`.
Zapis pojedynczej etykiety jest atomowy.

Cofnięcie zgody po wcześniejszym eksporcie odkłada etykietę do backupu, usuwa
wyłącznie pochodne pliki z `data/labeled/` i czyści `ground_truth`. Źródłowy JPEG
w `unlabeled/`, film i predykcje pozostają. Usunięte zadanie zgłaszane jest jako błąd;
nie usuwaj ręcznie projektu ani zadań powiązanych z datasetem.

## 06 — sprawdzenie

`check_data(check_content_duplicates=False)` liczy nagrania i zdjęcia, sprawdza
źródła, powiązania, statusy, duplikaty ID/ścieżek, brakujące eksporty i geometrię YOLO.
Porównuje etykiety z `ground_truth`; wykrywa także osierocone pliki etykiet.
Zgłasza liczbę błędów i listę przyczyn. Skrypt kończy się kodem 1 przy błędach.
`Nieoznaczone` obejmuje także zdjęcia czekające w Label Studio.

## 07 — przygotowanie danych i trening

`pipelines/07_train.py` korzysta z `configs/training.py`.
`PREPARE_ONLY=True` przygotowuje eksport bez treningu. `False` wyświetla
orientacyjny czas i wymaga wpisania `tak` przed uruchomieniem modelu.
Wybór źródeł, własnych nagrań i wyników: [TRAINING.md](TRAINING.md).

Opcja `check_content_duplicates=True` odczytuje zawartość wszystkich źródłowych
JPEG i wykrywa identyczne pliki SHA-256. Jest wyłączona domyślnie, żeby oszczędzać I/O.
Powtarzające się obrazy mogą być naturalne przy nieruchomej scenie; wymagają oceny.
Raport nie otwiera GUI ani nie łączy się z Label Studio; najpierw uruchom synchronizację.
