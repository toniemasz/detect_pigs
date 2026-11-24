# detect_pigs — od nagrania do oceny jedzenia

Stan lokalnego projektu z 16 listopada 2026 r. Opis opiera się na kodzie, notebookach, manifestach i zapisanych raportach. Wartości liczbowe poniżej pochodzą z istniejących ocen.

## Jak działa projekt

Jednostką podziału danych jest **nagranie**. Nagranie ma identyfikator, np. `rec_0003`. Z wybranych fragmentów obrazu powstają klatki, a człowiek zatwierdza na nich ramki świń i stref pobierania pokarmu. Dwa osobne detektory YOLO uczą się wykrywać te obiekty. Dla każdej wykrytej świni etap 10 wybiera paśnik i ocenia kontakt geometryczny. Dopiero świnie z wynikiem `at_feeder=true` trafiają do klasyfikacji jedzenia.

Są tu trzy odrębne pytania badawcze. **Gdzie jest świnia lub paśnik?** Ocenę opiera się na ręcznie zatwierdzonych ramkach. **Czy świnia jest przy paśniku?** Do oceny potrzebna jest ręczna decyzja o kontakcie. **Czy świnia je?** Do oceny potrzebna jest osobna ręczna decyzja o zachowaniu. Śledzenie ByteTrack i analiza XAI są odgałęzieniami projektu. Etapy 10 i 11 nie wymagają wykonania śledzenia.

## Mapa plików

### Pliki uruchamiane przez użytkownika

W tabeli podano nazwy z bieżącego katalogu `pipelines/`.

| Plik | Co robi i gdzie trafia wynik |
|---|---|
| `01_metadata.py` | Formularz Streamlit do wykrywania nagrań, przeglądania braków i edycji metadanych. Rejestr zapisuje się w `data/metadata/recordings.json`. |
| `02_extract_frames.py` | Panel ekstrakcji, podglądu, eksportu i importu. Pobiera nagranie do pliku tymczasowego, pozwala wybrać obszar zainteresowania (ROI) i odstęp czasowy. Klatki, ich opisy i manifest ekstrakcji trafiają do `data/frames/<ID>/`. |
| `roi.py` | Interaktywny wybór całego obrazu, prostokąta lub wielokąta. ROI decyduje, jaki fragment obrazu trafia do zbioru. |
| `03_export_ultralytics.py` | Obsługuje kartę eksportu klatek do oznaczenia. Paczka obrazów i lokalny manifest wiążący obrazy z ekstrakcją trafiają do `data/exports/`. |
| `04_import_ultralytics.py`, `import_dialog.py` | Pierwszy otwiera wspólny panel. Drugi obsługuje wybór pliku z oznaczeniami, potwierdzenie przeglądu i raport importu. |
| `04_annotate_pigs.py` | Lokalny edytor ramek świń. Człowiek przegląda propozycje detektora, dodaje lub poprawia ramki i zatwierdza wynik. Można zatwierdzić klatkę bez świń. |
| `04_annotate_feeder.py` | Na klatkach z zatwierdzonymi świniami człowiek wskazuje od zera do dwóch stref pobierania pokarmu. Zapis w `feeder/labels/` zachowuje świnie jako klasę 0 i dodaje paśniki jako klasę 1. |
| `prepare_dataset.py` | Wejście z terminala do przygotowania zbioru YOLO według wybranej nazwy i wersji w `data/metadata/datasets.json`. Podział edytuje strona `podzial_danych_treningowych.py`. |
| `05_trening_zwykly.ipynb` | Trenuje detektor świń na jednym podziale. Zawiera ustawienia modelu, przygotowanie eksperymentu, trening i wznowienie. |
| `05_pig_train.ipynb` | W obecnej konfiguracji przeprowadza walidację krzyżową według kojca. W każdej iteracji pozostawia jeden kojec do walidacji. Osobno rezerwuje `rec_0002` jako test. |
| `06_pig_evaluate.ipynb` | Wczytuje `best.pt`, ocenia wybrany zbiór, pokazuje metryki detekcji i zapisuje zestawienie do `results/training/historia_ocen.csv`. |
| `07_pig_predict.ipynb` | Predykcja na zdjęciu lub fragmencie nagrania. Pokazuje ramki, a oznaczony film zapisuje w `results/predictions/`. |
| `08_pig_track.ipynb` | Łączy detekcje świń między klatkami za pomocą ByteTrack. Film z identyfikatorami trajektorii zapisuje w `results/tracking/`. |
| `09_feeder_train.ipynb` | Przygotowuje eksport samych paśników, mapując źródłowe `Feeder=1` na treningowe `feeder=0`. Zapisana klatka bez paśnika jest przykładem negatywnym. Klatka bez zweryfikowanego pliku feeder zostaje pominięta. Obsługuje samo przygotowanie danych oraz trening. |
| `09_feeder_evaluate.ipynb` | Ocenia detektor paśnika, podaje precision, recall i mAP, zestawia TP/FP/FN według nagrania i pokazuje przykłady błędów. |
| `09_feeder_predict.ipynb` | Wykrywa strefę pobierania pokarmu na zdjęciu lub filmie. Zapisuje wizualizację i detekcje CSV/JSON w katalogu wyników etapu 09. |
| `10_pig_feeder_contact.ipynb` | Uruchamia oba detektory. Metoda A uznaje także dotknięcie krawędzi lub narożnika. Metoda B dzieli pole przecięcia przez pole ramki świni. Wybiera jeden paśnik według największego pokrycia. Zapisuje geometrię, pewność detekcji i decyzję do CSV/JSON. Identyfikatory dotyczą jednej klatki. |
| `10_pig_feeder_evaluate.ipynb` | Przygotowuje arkusz ręcznych decyzji, wyświetla ponumerowane świnie i porównuje A oraz B przy progach 1, 5, 10, 15 i 20%. Precision, recall i F1 liczy tylko na kompletnie ocenionych klatkach. |
| `11_eating_dataset.ipynb` | Pobiera dodatnie przypadki kontaktu z etapu 10. Człowiek oznacza każdą świnię jako `eating`, `not_eating` lub `unknown`. Powstają dwa zbiory: wycinek świni oraz świnia z fragmentem przypisanego paśnika i obrysem celu. Oba mają identyczne przypadki, klasy i podział. |
| `11_eating_train.ipynb` | Trenuje niezależny klasyfikator YOLO dla każdego wariantu wycinka. Każdy model ma własne wagi i historię. |
| `11_eating_evaluate.ipynb` | Dobiera próg pewności osobno na walidacji każdego klasyfikatora, następnie ocenia go na teście. Zapisuje m.in. macro F1, macierz pomyłek, odsetek odpowiedzi powyżej progu i ich poprawność. |
| `11_eating_predict.ipynb` | Klasyfikuje świnie przy paśnikach na zdjęciach, pokazuje decyzje obu modeli i zapisuje CSV/JSON. Rozróżnia jawną klasę `unknown` i odrzucenie z powodu niskiej pewności. |
| `../xai_analysis.ipynb` | Analizuje konkretną detekcję świni. Pokazuje mapy EigenCAM i zmianę odpowiedzi modelu po zasłonięciu części obrazu. |

### Moduły w services/

| Plik | Odpowiedzialność |
|---|---|
| `recordings.py` | Identyfikatory i rejestr nagrań, wykrywanie plików, kontrola metadanych oraz odczyt parametrów wideo. |
| `frames.py` | Pobranie materiału do ekstrakcji, zapis JPG i opisów, ROI, wznowienie i weryfikacja ekstrakcji. |
| `exports.py` | Wybór klatek do oznaczenia i przygotowanie paczek z manifestami. |
| `annotations.py` | Odczyt ZIP/NDJSON, kontrola klas i współrzędnych, powiązanie etykiet z właściwą klatką i zapis potwierdzeń importu. |
| `pig_review.py` | Stan edycji propozycji świń, wykrywanie duplikatów i przekazanie zatwierdzonych ramek do importera. |
| `datasets.py` | Wybór zatwierdzonych przykładów, walidacja podziału nagrań, kontrola przecieku danych, przygotowanie zbioru detekcyjnego i weryfikacja jego skrótów. |
| `training.py` | Ochrona eksperymentu przed nadpisaniem, sprawdzanie checkpointów przy wznowieniu, ocena zapisanych wag i odczyt metryk. |
| `evaluation.py` | Powiązanie wyników detekcji z obrazami i ramkami referencyjnymi oraz wizualizacja przeoczeń i fałszywych alarmów. |
| `video.py` | Odczyt przedziału filmu, załadowanie detektora świń, podgląd i zapis MP4 przez FFmpeg. |
| `feeder.py` | Sprawdzenie zgodności etykiety paśnika z zaakceptowaną etykietą świń, eksport jednoklasowy i zapis tabel detekcji. |
| `contact.py` | Uruchomienie dwóch detektorów, geometria ramek, przypisanie paśnika, rysowanie i zapis wyników kontaktu. |
| `contact_evaluation.py` | Arkusz ręcznych decyzji, sprawdzenie kompletności, dopasowanie wykrytej świni do referencyjnej według IoU i zliczenie TP/FP/FN. |
| `eating.py` | Zebranie przypadków kontaktu, przygotowanie obu wycinków, obsługa ręcznych zatwierdzeń, wspólny eksport oraz decyzja po zastosowaniu progu. |
| `eating_evaluation.py` | Predykcje na określonym podziale, wybór progu, metryki trzech klas i jakość odpowiedzi po odrzuceniu przypadków niepewnych. |
| `xai.py` | Analiza aktywacji, EigenCAM, zasłanianie fragmentów obrazu, porównanie obszarów i przygotowanie ilustracji. |
| `io.py`, `errors.py` | Ścieżki, sumy kontrolne, bezpieczny zapis, blokada treningu oraz obsługa błędów operacji na wielu plikach. |

### Konfiguracja, dane i testy

- `configs/settings.py` zawiera ścieżki projektu, nazwę klasy świń i wymagane pola nagrania. `data/metadata/datasets.json` przechowuje wersje nazwanych zbiorów, cele procentowe i etykiety. `configs/split.yaml` jest historycznym odniesieniem. Faktyczny podział zakończonego treningu należy czytać z **manifestu konkretnego eksperymentu**. `splits/example.json` jest pustym przykładem.
- `pyproject.toml` opisuje pakiet, zależności i konfigurację testów. `__init__.py` wyznaczają pakiety. `AGENTS.md` zawiera zasady pracy nad projektem. `README.md` opisuje aktualny przepływ pozyskiwania i oznaczania danych. `ARCHITECTURE.md` nadal odwołuje się m.in. do etapu 00 i poprzednich nazw notebooków. `docs/DATA_MANAGEMENT.md`, `docs/PIPELINES.md` i `docs/TRAINING.md` opisują również starszy układ katalogów, Label Studio i dawną konfigurację treningową.
- `data/videos/` wskazuje źródła wideo. `data/metadata/` zawiera rejestr, `data/frames/` klatki i etykiety, `data/exports/` paczki, `data/imports/` potwierdzenia adnotacji, a `data/backups/` kopie. W `models/` i `pipelines/*.pt` są lokalne wagi. Pochodzenie wag użytych w konkretnym eksperymencie sprawdza się w jego plikach. `results/` mieści wyniki, a `.gitignore` wyłącza z Git m.in. dane, wagi i wyniki. Pliki `.backup` są kopiami roboczymi.
- `tests/test_metadata.py` i `test_recordings_json.py` dotyczą rejestru; `test_roi.py` wyboru obszaru; `test_local_workflow.py` przebiegu pracy na danych lokalnych; `test_import_ultralytics.py` importu etykiet; `test_training.py` przygotowania zbiorów, treningu i ewaluacji; `test_xai.py` objaśnień detekcji. `test_feeder.py`, `test_contact.py` i `test_eating.py` odpowiadają etapom 09, 10 i 11. Samo istnienie testu lub notebooka nie potwierdza wykonania eksperymentu.

## Co rzeczywiście wiadomo o wynikach

W `results/training/` zapisano wagi detektorów świń, m.in. `detekcja_01`, `detekcja_03_yolo26s` oraz przebiegi walidacji według kojców 13 i 31. Jest też starszy eksperyment `train_0001` z innym układem manifestu. W `results/tracking/` znajduje się film ze śledzeniem, a w `results/xai/` zapisane analizy. Dla kontaktu jest arkusz ręcznych oznaczeń. W przeglądanym katalogu wyników brak trwałego eksperymentu feeder i wyników treningu eating. Kod tych etapów opisuje dostępny proces.

### Przykład karty — detekcja_01

**Zadanie:** wykrywanie świń. **Model startowy:** YOLO11n, Ultralytics 8.4.199. **Ocenione wagi:** `weights/best.pt`.

| Część | Nagrania | Kojce | Klatki | Zatwierdzone ramki świń |
|---|---|---|---:|---:|
| Trening | rec_0004, rec_0005, rec_0007, rec_0008 | 31, 13 | 172 | 6739 |
| Walidacja | rec_0002 | 21 | 29 | 1060 |
| Test | rec_0003 | 42 | 11 | 846 |

| Część | Precision | Recall | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|
| Walidacja | 97,97% | 98,11% | 99,39% | 87,96% |
| Test | 75,48% | 59,24% | 62,82% | 37,36% |

**Warunki oceny.** Oba nagrania wykonano kamerą GoPro Hero 5 nad kojcem. Walidacyjne `rec_0002` ma obraz źródłowy 1920 × 1080 i pełny kadr. Testowe `rec_0003` ma obraz źródłowy 3840 × 2160 i wielokątny ROI. W oznaczonych klatkach walidacyjnych przypada średnio 36,6 ramki świni na klatkę, a w testowych 76,9. Test obejmuje jeden kojec i jedno nagranie. Znana jest więc różnica warunków, ale nie da się rozdzielić wpływu kadru, liczby widocznych zwierząt i pozostałych cech sceny. Oświetlenie `rec_0003` pozostaje nieopisane.

Źródła przykładu: [podział i wersja próbek](../results/training/detekcja_01/dataset/experiment.yaml), [model bazowy](../results/training/detekcja_01/model.yaml), [liczebności i walidacja](../results/training/historia_ocen.csv), [metryki testowe](../results/training/detekcja_01/test_3c7e3poq/metrics.yaml), [metadane nagrań](../data/metadata/recordings.json).

**Porównanie modeli.** Na tej samej walidacji `rec_0002` model `detekcja_03_yolo26s` osiągnął mAP50–95 **92,56%**, o **4,60 punktu procentowego** więcej niż `detekcja_01`. W jego zapisanym podsumowaniu komórki metryk testowych są puste. W przebiegach `cv_val_13` i `cv_val_31` to samo `rec_0002` pełni rolę testu. Dlatego obok każdego wyniku potrzebne są zarówno ID nagrań, jak i rola zbioru w danym eksperymencie. [Zestawienie oceny YOLO26s](../results/training/detekcja_03_yolo26s/ocena_val_ykpht9ou/podsumowanie.csv)

## Propozycja systemu zarządzania wynikami

### 1. Jeden opis warunków na nagranie

Proponuję mały słownik `docs/warunki_nagran.csv`, po jednym wierszu na `recording_id`. Kamera, położenie, kojec, rozdzielczość i ROI już są w rejestrze lub manifeście ekstrakcji — można je dołączać po ID. W nowej tabeli człowiek uzupełnia wyłącznie informacje jakościowe.

| Pole | Przykładowe wartości lub reguła |
|---|---|
| `oswietlenie` | dobre, słabe, nierównomierne, zmienne, nieocenione |
| `kadr` | cały kojec, fragment kojca, zbliżenie paśnika, zmienny, nieoceniony |
| `widocznosc_pasnika` | pełna, częściowa, poza kadrem, zmienna, nieoceniona |
| `zasloniecia` | małe, częste, zmienne, nieocenione |
| `zrodlo_opisu`, `uwaga` | np. „opis w rejestrze” albo „przegląd klatek”, z ID klatki lub zakresem czasu, jeśli obserwacja dotyczy fragmentu |

W rejestrze dziewięć nagrań ma dosłowny opis „Słabe oświetlenie”: `rec_0014`, `0016`, `0018`, `0020`, `0022`, `0024`, `0026`, `0028`, `0031`. To gotowe wpisy ze wskazanym źródłem. Przykładowo `rec_0013` i `rec_0014` mają ten sam kojec 11 i położenie kamery „sufit”; tylko drugie ma opis słabego światła. Pierwsze wymaga przeglądu przed przypisaniem go do grupy „dobre światło”. „Inny kadr” ma sens względem konkretnego treningu. W opisie nagrania lepiej wpisać cechę obserwowalną, np. „kamera na ścianie”, a w karcie eksperymentu wskazać różnicę względem treningu.

### 2. Karta eksperymentu i indeks ocen

**Karta** powinna odpowiadać na pytanie „co dokładnie wytrenowano i jak to sprawdzono?”. Proponowana lokalizacja to `docs/wyniki/<etap>/<run_id>.md`. Mały raport można wersjonować, a obrazy, filmy i wagi dalej przechowywać lokalnie. Karta powinna zawierać:

1. Zadanie, klasy, wariant danych i model początkowy. Dla kontaktu także oba detektory i metodę geometryczną; dla eating dodatkowo wersję wyników kontaktu, wariant wycinka i wersję zatwierdzonych etykiet.
2. Tabelę train/val/test jak w przykładzie: nagrania, kojce, liczby klatek i obiektów lub przypadków. Przy klasyfikacji także liczebność każdej klasy.
3. Warunki występujące w treningu i w ocenie, ze wskazaniem nowych kojców, ustawień kamery lub warunków oświetlenia oraz brakujących opisów.
4. Wynik z nazwą zbioru, checkpointem, wersją manifestu, jednostką oceny i progami. Osobno informację o liczbie ręcznie zatwierdzonych przykładów i liczbie pominiętych.
5. Jedno krótkie zdanie interpretacji oraz odnośniki do źródłowych metryk i kilku przykładów błędów przez ID nagrania i klatki. Status powinien odróżniać np. „przygotowano dane”, „wytrenowano”, „oceniono na walidacji”, „oceniono na teście” i „brak ręcznej referencji”.

**Indeks** proponuję zapisać w `docs/wyniki/indeks.csv`. Jeden wiersz odpowiada jednej ocenie: eksperyment, wariant, checkpoint, identyfikator podziału, val/test, grupa warunków, liczba nagrań i przypadków, główna metryka, wartość i ścieżka do karty. Osobne wiersze dla „cały test” i „słabe światło” umożliwiają filtrowanie bez kopiowania danych. Przy braku oceny pole wartości zostaje puste; brak pomiaru i wynik równy zero mają różne znaczenie.

### 3. Co pokazywać w raporcie zależnie od etapu

| Zadanie | Wyniki do pokazania | Jak czytać wynik |
|---|---|---|
| Detekcja świń i paśników | Precision, recall, mAP50, mAP50–95; TP/FP/FN przy progu stosowanym na filmie | Podaj próg i liczby referencyjnych obiektów. Pokaż wyniki całego zbioru i każdego nagrania. Dla grupy „słabe światło” mAP należy policzyć na predykcjach tej grupy; średnia z mAP nagrań opisuje inną wielkość. |
| Śledzenie | Przykładowy fragment z ID; przy ręcznie oznaczonych trajektoriach także zmiany ID lub IDF1 | Sam film pozwala na przegląd jakościowy. Ilościowa ocena ciągłości wymaga referencyjnej tożsamości zwierząt między klatkami. |
| Kontakt | P/R/F1 dla A i progów B, liczba kompletnie ocenionych klatek, liczba ręcznych true/false | Porównuj metody na tych samych ręcznych ocenach i z tymi samymi detektorami. W raporcie końcowym zachowaj próg wybrany na walidacji. |
| Jedzenie | Accuracy, precision/recall klas, macro F1, macierz pomyłek, coverage i poprawność po odrzuceniu | Porównuj Pig Only i Pig + Feeder na identycznych przypadkach. Wskaż, ile przykładów stanowi ręczne unknown, a ile wyników odrzucono przez próg. Ocena jest warunkowa: obejmuje świnie zakwalifikowane do kontaktu przez etap 10. |

### Kolejność wdrożenia

Najpierw warto uzupełnić karty dwóch istniejących detektorów świń i opisy nagrań faktycznie występujących w ich podziałach. Dane liczbowe można od razu wziąć z obecnych plików. Następnie dopisać potwierdzone warunki do dziewięciu nagrań ze słabym światłem i sprawdzić dostępność ręcznych etykiet przed zaplanowaniem takiej oceny. Dopiero gdy układ kart sprawdzi się na tych przykładach, warto generować indeks i część liczbową automatycznie z manifestów i raportów. Opis warunków i interpretacja pozostają decyzjami człowieka.
