# Instrukcje dla agentów

- Prosty projekt studencki: funkcje w `pipelines/`, ustawienia w `configs/`.
- Metadane nagrań i ROI: jeden plik `data/recordings.json`. Klatki i etykiety: FiftyOne.
  Bez własnej bazy/backendu. Dawny dataset `pigs_recordings` nie jest używany.
- `predictions` to YOLO; `ground_truth` to wyłącznie zatwierdzone anotacje Label Studio.
- Nie usuwaj źródeł. Przed zmianą eksportowanych etykiet wykonuj backup.
- Bez treningu, splitów, dodatkowych aplikacji GUI, commitów i push bez osobnego polecenia.
  Skrypt 02 korzysta z natywnego okna OpenCV do wyboru ROI zgodnie z żądaniem użytkownika.
- Oszczędzaj tokeny: najpierw `git status --short`, potem czytaj tylko pliki istotne
  dla zadania. Łącz niezależne odczyty. Nie skanuj `.venv/`, danych, obrazów ani wag.
- Nie powtarzaj odczytów bez powodu. Nie uruchamiaj pipeline'ów na danych użytkownika
  do sprawdzenia kosmetycznej zmiany. Testy dobieraj do zmiany; po sukcesie nie powtarzaj.
- Zależności importuj dopiero tam, gdzie są używane; testy logiki nie wymagają serwerów.
- Aktualizuj tylko dokumentację zmienianego zachowania. Odpowiedź: wynik, testy, ograniczenia;
  bez wklejania kodu i długich logów. Nie instaluj ponownie dostępnych zależności.


## 1. Sposób pracy

- Wykonuj wyłącznie zadanie zlecone przez użytkownika. Nie dodawaj funkcjonalności ani ulepszeń na własną rękę.
- Pomagaj w realizacji projektu, ale nie przejmuj samodzielnie decyzji badawczych ani nie wykonuj całych etapów pracy magisterskiej bez polecenia.
- Wybieraj najprostsze poprawne rozwiązanie. Stosuj Clean Code, DRY, KISS i unikaj overengineeringu.
- Minimalizuj zużycie tokenów: ogranicz analizę, odczyty plików, wywołania narzędzi i długość odpowiedzi do tego, co niezbędne.
- Nie powtarzaj tych samych analiz i nie czytaj ponownie niezmienionych plików bez potrzeby.
- Nie uruchamiaj treningu, inferencji, ewaluacji ani modeli AI bez wyraźnego polecenia.
- Nie wykonuj czasochłonnych operacji, pobierania dużych datasetów ani instalacji dużych zależności bez polecenia.
- Nie twórz ani nie aktualizuj dokumentacji bez wyraźnego polecenia, z wyjątkiem zasad dotyczących ARCHITECTURE.md.

## 2. ARCHITECTURE.md — mapa projektu

- `ARCHITECTURE.md` jest główną mapą struktury projektu, modułów, plików, zależności i przepływu danych.
- Przed zadaniem przeczytaj `ARCHITECTURE.md`, a następnie wyłącznie pliki potrzebne do realizacji zadania.
- Nie przeszukuj całego repozytorium, jeśli lokalizację odpowiedniego kodu można ustalić z `ARCHITECTURE.md`.
- Traktuj `ARCHITECTURE.md` jako punkt wyjścia do nawigacji, a rzeczywisty kod jako źródło prawdy o implementacji.
- Jeśli dokument nie zgadza się z kodem, zweryfikuj rozbieżność, poinformuj użytkownika i popraw odpowiedni fragment `ARCHITECTURE.md`.
- Jeśli zmieniasz strukturę projektu, ścieżki, odpowiedzialności modułów lub przepływ danych, zaktualizuj odpowiednią część `ARCHITECTURE.md`.
- Nie aktualizuj pozostałej dokumentacji bez polecenia.
- Zachowuj dokument zwięzły: mapa plików, ich odpowiedzialności i najważniejszych zależności, bez opisywania każdego szczegółu implementacji.

## 3. Dane i metadane

- Nigdy nie wymyślaj ani nie ukrywaj brakujących danych, błędów, etykiet czy wyników.
- Brak wartości zapisuj jawnie, np. `null`. Nie zastępuj nieznanych wartości zerem.
- Nie usuwaj ani nie nadpisuj oryginalnych nagrań, zdjęć, etykiet, modeli i wyników bez polecenia.
- `recordings.json` jest głównym rejestrem metadanych nagrań, niezależnym od FiftyOne i Label Studio.
- Każde nagranie ma stabilny identyfikator, np. `rec_0001`, a klatki zachowują powiązanie z nagraniem.
- Podziały `train/val/test` zapisuj osobno dla każdego eksperymentu. Nigdy nie przypisuj nagrania na stałe do jednego zbioru.
- Zapobiegaj data leakage, w szczególności między klatkami tego samego nagrania.
- Rozróżniaj niezweryfikowane predykcje modelu od zatwierdzonych adnotacji.

## 4. Kod i testowanie

- Przed zmianą sprawdź istniejące rozwiązanie i modyfikuj tylko niezbędne fragmenty.
- Nie przepisuj działającego kodu ani nie zmieniaj niezwiązanych modułów.
- Nie ukrywaj wyjątków, nie stosuj `except: pass` i nie zgłaszaj fałszywego sukcesu.
- Testuj zmienioną logikę możliwie małym kosztem, bez uruchamiania modeli AI.
- Nie uruchamiaj automatycznie całego zestawu testów, kosztownych benchmarków ani długich procesów.
- Testy nie mogą modyfikować rzeczywistych danych.
- Jeżeli czegoś nie przetestowano, wyraźnie to zaznacz.
- Nie dodawaj nowych zależności bez rzeczywistej potrzeby.

## 5. Eksperymenty Computer Vision

- Oddzielaj detekcję, tracking, liczenie świń i analizę zachowań.
- Nie traktuj liczby detekcji jako pewnej liczby rzeczywistych świń.
- Zachowuj powtarzalność eksperymentów: konfigurację, model, wersję danych, podział zbiorów i wyniki.
- Nie fabrykuj wyników, nie ukrywaj nieudanych eksperymentów ani ograniczeń modeli.
- Nie wykorzystuj zbioru testowego do strojenia modelu.
- Decyzje dotyczące metodyki badań pozostaw użytkownikowi, przedstawiając tylko potrzebne wyjaśnienia i możliwości.

## 6. Git i bezpieczeństwo

- Nie wykonuj commit, push, pull request, reset ani innych operacji zmieniających historię Git bez wyraźnego polecenia.
- Nie cofaj zmian użytkownika.
- Przed operacjami grożącymi utratą danych wykonaj odpowiednie zabezpieczenie i uzyskaj zgodę.
- Nie zapisuj sekretów w kodzie ani repozytorium.

## 7. Komunikacja

- Odpowiadaj krótko, konkretnie i po polsku.
- Nie przedstawiaj długich planów ani wyjaśnień, jeżeli nie zostały requested.
- Nie opisuj szczegółowo oczywistych zmian.
- Po wykonaniu zadania podaj tylko:
  1. Co zmieniono.
  2. Czy sprawdzono działanie.
  3. Ewentualne błędy lub ograniczenia.
- Nie twórz osobnych podsumowań ani plików dokumentacji.
- Nie deklaruj sukcesu bez weryfikacji.

## Zasada nadrzędna

Wykonuj dokładnie to, o co poprosił użytkownik, przy minimalnej liczbie operacji i minimalnym zużyciu tokenów. Nie uruchamiaj modeli, nie wykonuj dodatkowych zadań i nie rozszerzaj zakresu prac samodzielnie. Chronić dane i jawnie zgłaszać wszelkie problemy.

