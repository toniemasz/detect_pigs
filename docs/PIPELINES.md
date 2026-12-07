# Pipeline’y — co uruchomić

Pipeline kontaktu i jedzenia obejmuje cztery notebooki i stronę do oznaczania.
Pozostałe etapy zachowują nazwy plików w katalogach odpowiadających ich zadaniom.
Kod wspólny pozostaje w `services/`; dane i wyniki zachowały dotychczasowe ścieżki.

## Mapa

Porównanie detektorów świń: [przygotowanie danych](../pipelines/treningi/00_przygotuj_dane.ipynb),
[jeden trening](../pipelines/treningi/01_szablon_treningu.ipynb),
[ocena i porównanie](../pipelines/treningi/02_porownanie_detektorow.ipynb),
[strojenie zwycięzcy](../pipelines/treningi/03_strojenie_detektora.ipynb).
Przed nimi przeczytaj [instrukcję Windows i NVIDIA/CUDA](../pipelines/treningi/00_START_WINDOWS_NVIDIA.txt).
Szczegóły konfiguracji i kolejność wyboru opisuje [instrukcja treningu](TRAINING.md#porównanie-detektorów-świń).

| Plik | Zastosowanie |
|---|---|
| [anotacje/03_export_ultralytics.py](../pipelines/02%20anotacje/03_export_ultralytics.py) | Panel eksportu nieoznaczonych klatek do Ultralytics. |
| [anotacje/04_annotate_feeder.py](../pipelines/02%20anotacje/04_annotate_feeder.py) | Ręczne ramki paśników na zdjęciach z oznaczonymi świniami. |
| [anotacje/04_annotate_pigs.py](../pipelines/02%20anotacje/04_annotate_pigs.py) | Edytor propozycji i ramek świń; przyjmuje także kolejkę z 06_02. |
| [anotacje/04_import_ultralytics.py](../pipelines/02%20anotacje/04_import_ultralytics.py) | Wspólny panel importu zatwierdzonych oznaczeń. |
| [anotacje/06_02_pig_annotation_review.ipynb](../pipelines/02%20anotacje/06_02_pig_annotation_review.ipynb) | Przegląd pominiętych anotacji: modele CV, kolejka podejrzanych zdjęć i edytor. |
| [anotacje/import_dialog.py](../pipelines/02%20anotacje/import_dialog.py) | Obsługa importu i jego raportu dla interfejsów; nie uruchamiaj osobno. |
| [dane/01_metadata.py](../pipelines/01%20dane/01_metadata.py) | Wykrywanie nagrań, formularz metadanych i przegląd braków. |
| [dane/02_extract_frames.py](../pipelines/01%20dane/02_extract_frames.py) | Wspólny panel: ekstrakcja, podgląd klatek, eksport i import oznaczeń. |
| [dane/podzial_danych_treningowych.py](../pipelines/03%20podział%20danych/podzial_danych_treningowych.py) | Nazwane wersje zbiorów, kafelki nagrań, cele procentowe i powiązane eksperymenty. |
| [dane/roi.py](../pipelines/01%20dane/roi.py) | Moduł selektora ROI używany przez ekstrakcję; nie uruchamiaj osobno. |
| [detekcja_pasnikow/09_feeder_evaluate.ipynb](../pipelines/detekcja_pasnikow/09_feeder_evaluate.ipynb) | Ocena detektora paśników. |
| [detekcja_pasnikow/09_feeder_predict.ipynb](../pipelines/detekcja_pasnikow/09_feeder_predict.ipynb) | Predykcja paśników. |
| [detekcja_pasnikow/09_feeder_train.ipynb](../pipelines/detekcja_pasnikow/09_feeder_train.ipynb) | Trening detektora paśników. |
| [detekcja_swin/05_pig_train.ipynb](../pipelines/detekcja_swin/05_pig_train.ipynb) | Osobny wariant CV według kojców; stały test poza rotacją. |
| [detekcja_swin/05_trening_zwykly.ipynb](../pipelines/detekcja_swin/05_trening_zwykly.ipynb) | Trening lub wznowienie detektora świń na stałym podziale. |
| [detekcja_swin/06_01_pig_errors.ipynb](../pipelines/detekcja_swin/06_01_pig_errors.ipynb) | Wyświetlanie wybranej liczby zdjęć z błędami modelu. |
| [detekcja_swin/06_pig_evaluate.ipynb](../pipelines/detekcja_swin/06_pig_evaluate.ipynb) | Ocena wybranego modelu na nazwanej wersji zbioru. |
| [detekcja_swin/07_pig_predict.ipynb](../pipelines/detekcja_swin/07_pig_predict.ipynb) | Predykcja na zapisanym zbiorze lub opcjonalnie pojedynczym wejściu. |
| [detekcja_swin/08_pig_track.ipynb](../pipelines/detekcja_swin/08_pig_track.ipynb) | Śledzenie świń przez ByteTrack. |
| [detekcja_swin/xai_analysis.ipynb](../pipelines/detekcja_swin/xai_analysis.ipynb) | Analiza konkretnej detekcji: mapy cech, EigenCAM i zasłanianie fragmentów. |
| [eksperymenty/13_experiments.ipynb](../pipelines/eksperymenty/13_experiments.ipynb) | Przegląd kart, wersji, wyników historycznych i filtr zbioru. |
| [eksperymenty/podsumowanie_stary_nowy.ipynb](../pipelines/eksperymenty/podsumowanie_stary_nowy.ipynb) | Porównanie starych i nowych detektorów świń i paśników, wspólna walidacja, zdjęcie z każdego nagrania, jasny i ciemny test nowego modelu, zapisany przykład kontaktu oraz klasyfikacja na 998 i 1671 przypadkach. Uruchomienie wykonuje oceny bez treningu i publikowania do HF. |
| [01_contact.ipynb](../pipelines/kontakt_i_jedzenie/01_contact.ipynb) | Kontakt metodami A/B, predykcja oraz ocena kontaktu; wybór metody na walidacji. |
| [02_eating_dataset.ipynb](../pipelines/kontakt_i_jedzenie/02_eating_dataset.ipynb) | Przyrostowe przygotowanie przypadków, podgląd i wersjonowany eksport pig_only oraz pig_feeder. |
| [03_eating_train.ipynb](../pipelines/kontakt_i_jedzenie/03_eating_train.ipynb) | Trening, wznowienie lub nowy eksperyment z wcześniejszych wag. |
| [04_eating_evaluate_predict.ipynb](../pipelines/kontakt_i_jedzenie/04_eating_evaluate_predict.ipynb) | Walidacja, test i predykcja; podgląd wybranej liczby błędów. |
| [annotate_eating.py](../pipelines/kontakt_i_jedzenie/annotate_eating.py) | Streamlit: oznaczanie kontaktu oraz eating / not_eating / unknown z podglądem zdjęcia i wycinków. |

## Uruchamianie

Korzystaj z interpretera projektu. Przy pierwszej instalacji wykonaj z katalogu
głównego `python -m pip install -e ".[train,annotate,notebook]"`. Instalacja edytowalna
udostępnia `configs`, `services` i `pipelines` również notebookom w podkatalogach.

Przykładowe polecenia, uruchamiane z katalogu głównego projektu:

```sh
python pipelines/dane/01_metadata.py
python pipelines/dane/02_extract_frames.py
python pipelines/dane/podzial_danych_treningowych.py
python pipelines/anotacje/03_export_ultralytics.py
python pipelines/anotacje/04_import_ultralytics.py
python -m pipelines.anotacje.04_annotate_pigs
python -m pipelines.anotacje.04_annotate_feeder rec_0002
```

Pliki Streamlit uruchamiają serwer przy zwykłym Run. W ekstrakcji zachowano
wyłączenie obserwowania plików. Eksport i import otwierają wspólny panel ekstrakcji.
Skrypty są nadal dostępne przez Run w PyCharm po wskazaniu ich nowych ścieżek.
Notebooki otwieraj z nowych katalogów i wybieraj komórki świadomie — część uruchamia trening.

## Typowy przebieg

1. `dane/01_metadata.py`: dodaj nagrania, uzupełnij metadane.
2. `dane/02_extract_frames.py`: wybierz nagrania, interwał i ROI; utwórz klatki.
3. `anotacje/`: wyeksportuj zdjęcia, zaimportuj zatwierdzone ramki lub użyj edytora.
4. `dane/podzial_danych_treningowych.py`: zapisz nazwę i wersję zbioru.
5. `detekcja_swin/05_trening_zwykly.ipynb`: uruchom nowy trening albo jawne wznowienie.
6. `detekcja_swin/06_pig_evaluate.ipynb`: oceń model na wybranym zbiorze.
7. `detekcja_swin/06_01_pig_errors.ipynb`: obejrzyj wybraną liczbę błędów.
8. `eksperymenty/13_experiments.ipynb`: przejrzyj zapisane wyniki.

CV w `05_pig_train.ipynb` to osobny wariant. Notebook nie losuje ponownie
zapisanych zbiorów; rotuje kojce tylko w swoich przebiegach treningowych.
Paśniki, kontakt i jedzenie mają własne katalogi, ale korzystają z tych samych
ID nagrań i nazwanych wersji zbiorów.

## Korekta pominiętych świń

`anotacje/06_02_pig_annotation_review.ipynb` przygotowuje modele CV według kojca
i kolejkę detekcji bez pasującej anotacji. Train/val sprawdza model, który nie
trenował na danym kojcu. Test korzysta z osobno wybranego modelu i kontroli rozłączności.

Edytor pokazuje wszystkie ramki zdjęcia i propozycje. Enter akceptuje, E edytuje,
D odrzuca, A dodaje ręcznie, Z cofa, S zapisuje zdjęcie i przechodzi dalej.
Postęp pozostaje w `results/annotation_review/`; zapisane zdjęcia są pomijane przy
kolejnym otwarciu. Nowa analiza wymaga nowej nazwy kolejki.

Po poprawkach zapisz nową wersję zbioru na stronie, zachowując przydziały nagrań.
Dotychczasowe wersje i wyniki pozostają niezmienione. Brak propozycji modelu nie
gwarantuje kompletności anotacji.

## Zachowane pliki i ścieżki

Wagi `pipelines/*.pt` pozostają na miejscu. Notebooki treningowe wskazują je
przez katalog główny projektu, niezależnie od katalogu uruchomienia.
Pliki `.backup` pozostają historycznymi plikami roboczymi i nie są punktami startowymi.
Przenoszenie kodu nie zmienia metadanych, etykiet, snapshotów ani wyników w `data/` i `results/`.

Szczegóły: [trening](TRAINING.md), [dane](DATA_MANAGEMENT.md), [architektura](../ARCHITECTURE.md).

## Kontakt i jedzenie: nowe dane i kontynuacja

W każdym notebooku ustawienia są na początku. `DEVICE` wybiera CPU, MPS albo
CUDA, a `PREVIEW_COUNT` ogranicza liczbę przykładowych zdjęć (0 wyłącza podgląd).
Każdy etap korzysta z zapisanych wejść, bez ponownego uruchamiania wcześniejszych.
`SAVE_MODE` steruje lokalnym zapisem wybranych wyników oceny i predykcji. Treningi raportują metryki do opcjonalnego projektu W&B. Robocze oznaczenia,
eksporty danych i checkpointy są zapisywane niezależnie, aby umożliwić kontynuację.

Oznaczanie kontaktu i jedzenia:

```sh
python pipelines/kontakt_i_jedzenie/annotate_eating.py
```

Po dodaniu zdjęć wykonaj kontakt dla nowych wejść. W notebooku 02 wskaż nowe
wyniki kontaktu i dotychczasową sesję oznaczania. Stare decyzje zostają zachowane;
zmienione obrazy lub ramki wymagają ponownej oceny. Wyłączone przypadki pozostają
w historii, ale nie są eksportowane. Strona pokazuje pełne zdjęcie i oba wycinki.

Nowy eksport wymaga nowej nazwy katalogu. W notebooku 02 parametr `FROZEN` wskazuje wersję przypadków. Po zmianie anotacji wybierz nową wersję. Eksport i badania binarne korzystają ze wspólnego cache wycinków w `results/cache/eating`.
Podział pochodzi z wybranej wersji zbioru i nie jest ponownie losowany. Detekcje
oraz wyniki klasyfikacji są zapamiętywane według zawartości zdjęć, wag i parametrów.

W notebooku 03 `resume` kontynuuje przerwany trening na tym samym zbiorze.
`finetune` tworzy nowy eksperyment z wcześniejszych wag na rozszerzonym zbiorze.
Kontrola rozłączności uwzględnia również kojce użyte przez wcześniejsze modele.
W notebooku 04 wybierz `validation`, `test` albo `predict`. Test i predykcja
używają progów zapisanych na walidacji. Zachowaj raport walidacji (`metrics` w `KEEP`),
aby wykorzystać go w oddzielnej sesji.

Dotychczasowe wyniki pozostają w swoich katalogach. Historyczne manifesty bez sum
kontrolnych mają ograniczone możliwości sprawdzenia zmian; nowe eksporty zapisują
sumy zdjęć i wycinków. Trening informuje o odczytaniu starszego formatu.
