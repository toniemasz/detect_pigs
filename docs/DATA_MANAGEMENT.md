# Gdzie zapisują się dane

W katalogu projektu:

```text
data/
├── recordings.json       # wszystkie metadane nagrań, ROI i status ekstrakcji
├── videos/               # oryginalne filmy; rejestracja ich nie przenosi
├── unlabeled/            # wycięte klatki źródłowe
├── labeled/images/       # kopie zatwierdzonych klatek
├── labeled/labels/       # zatwierdzone etykiety YOLO
├── labeled/FaroPigSeg/   # osobne pobrane źródło: train/val/test, images + labels
└── backups/labels/       # poprzednie wersje eksportowanych etykiet
models/                   # wagi YOLO
runs/train/<nazwa>/        # dowiązania zdjęć, eksport etykiet, wyniki i nowe wagi
```

## Jeden plik metadanych nagrań

Skrypt 01 wywołuje `add_video()`, które zapisuje dane bezpośrednio do
`data/recordings.json`. Nie zapisuje ich w bazie FiftyOne. Plik możesz otworzyć
w PyCharm. Każde ID ma własny wpis:

```json
{
  "REC_0001": {
    "recording_id": "REC_0001",
    "filepath": "/ścieżka/do/filmu.mp4",
    "recording_date": "2026-10-17",
    "farm": "Gospodarstwo",
    "building": "A",
    "pen": "5",
    "camera": "GoPro Hero 5",
    "extraction_roi": null,
    "extraction_completed": false
  }
}
```

Przykład jest skrócony. Pełny wpis zawiera również SHA-256, pozycję kamery, rodzaj
nagrania, opis, opcjonalną liczbę świń i `metadata` z FPS, wymiarami, długością,
liczbą klatek i rozmiarem pliku. Ekstrakcja zapisuje `extraction_roi` jako
`[x, y, width, height]` w pikselach filmu i swój interwał.
Dla nieregularnego obszaru `extraction_polygon` zawiera narożniki `[x, y]`, a ROI
jest obejmującym je prostokątem. JPEG poza wielokątem ma czarne tło. Dla zwykłego
prostokąta lub całego kadru `extraction_polygon` ma wartość `null`.
Dopiero `extraction_roi: null` oznacza brak wybranego obszaru;
przy kolejnym uruchomieniu otworzy się wtedy okno wyboru. `extraction_completed=true`
oznacza ukończony przebieg. JSON zapisywany jest atomowo. Uruchamiaj jednego writera naraz.

Nie zmieniaj ROI przy istniejących klatkach: obrazy i etykiety odnoszą się do
wcześniejszego kadru. Przed ponowną ekstrakcją z innym ROI usuń dotychczasowe
klatki i ich rekordy, po sprawdzeniu anotacji oraz ewentualnych zadań Label Studio.
Usunięcie samego ROI przy istniejących rekordach wstrzyma ekstrakcję.

## Klatki i etykiety

FiftyOne przechowuje jeden trwały dataset `pigs_frames`: ścieżkę JPEG, `frame_id`,
`recording_id`, numer i czas klatki, wymiary zdjęcia, status, `predictions`,
oddzielne `ground_truth`, identyfikatory zadań Label Studio i hash synchronizacji.
Lokalizację jego bazy sprawdzisz przez `fiftyone.config.database_dir`; domyślnie
jest to `~/.fiftyone/var/lib/mongo`. Stary dataset `pigs_recordings` pozostawiony
po migracji nie jest już źródłem danych i nie jest aktualizowany.

Zdjęcie `REC_0001_F000090.jpg` należy do wpisu `REC_0001` w JSON.
`get_frame_metadata("REC_0001_F000090")` zwraca rekord klatki i metadane nagrania
odczytane z JSON. Przy 30 FPS numer 90 oznacza czas 3 s; numerujemy klatki od zera.

Statusy: `unlabeled` → `in_label_studio` → `approved`. Predykcja nie jest zgodą.
`data/unlabeled/` zachowuje klatkę także po zatwierdzeniu; `labeled/` jest eksportem.
Pary JPEG i TXT mają tę samą nazwę. Wiersz YOLO to `0 cx cy width height`,
ze współrzędnymi znormalizowanymi do wyciętego zdjęcia. Klasa 0 oznacza `pig`.
Pusty zatwierdzony TXT oznacza zdjęcie bez świń.

Pobrane zbiory pozostają osobnymi katalogami `data/labeled/<nazwa>/`.
Nie są importowane do `ground_truth` własnych klatek. Wybór źródeł i podziałów
do treningu opisuje [TRAINING.md](TRAINING.md). Eksport wskazuje oryginalne zdjęcia
przez dowiązania i zapisuje osobne etykiety;
konwersja wielokątów do prostokątów nie modyfikuje pobranego zbioru.

## Kopie i ograniczenie zbędnej pracy

Synchronizacja zachowuje poprzednie etykiety w `data/backups/labels/` przed ich
zmianą lub wycofaniem. To nie jest pełny backup projektu. Archiwizuj JSON,
filmy, klatki, modele, dane Label Studio i dataset FiftyOne. Eksport datasetu
FiftyOne bez mediów wymaga osobnego zachowania wskazanych plików zdjęć.

Lista nagrań odczytuje mały JSON, nie otwiera filmów. Ekstrakcja pomija zapisane
klatki, YOLO pomija istniejące wyniki, import pomija zadania, a synchronizacja
pomija niezmienione etykiety. `AGENTS.md` i `.ignore` ograniczają skanowanie danych,
wag i środowisk podczas pracy nad kodem. Sekrety są w zmiennych środowiskowych.
