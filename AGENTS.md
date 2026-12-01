# Praca w detect_pigs

- Stosuj KISS, DRY i YAGNI. Wybieraj czytelny kod, natywne funkcje bibliotek i istniejące moduły. Dodawaj abstrakcje tylko dla rzeczywistych potrzeb.
- Zachowuj sposób pracy w Streamlit, organizację źródeł, metadane nagrań i zatwierdzone anotacje. Zakończone runy i historyczne wersje danych są niezmienne.
- Każdy nowy eksperyment korzysta ze wspólnego cyklu życia runu, zapisu konfiguracji, checkpointów, metryk i pochodzenia danych. Rozróżniaj grupę badawczą, pojedynczy trening, wersję zbioru, reprezentację wejścia i niezależną ewaluację.
- Podziały i wersje danych należą do services/datasets.py. Zamrażaj listy próbek, etykiety, sumy kontrolne i przypisanie całych kojców. Porównuj warianty na tych samych przypadkach. Do wyboru wariantu używaj walidacji.
- Przygotowanie wejścia klasyfikatora należy do services/eating.py. Wykorzystuj istniejące źródła i cache. Unikaj zbędnych kopii obrazów, wag, metadanych i wyników.
- W notebookach trzymaj parametry i jawne kroki pracy z modelem. Wspólna infrastruktura należy do services/. Zapisuj stan potrzebny do odtworzenia każdego treningu. Ujawniaj brakujące dane historyczne.
- Synchronizację realizują services/huggingface.py i services/wandb_tracking.py. Lokalne pliki są podstawą pracy. Chroń dane zdalne przed nadpisaniem.
- Obsługuj macOS, Windows i Colab. Używaj przenośnych ścieżek. Nie ukrywaj błędów ani nie komentuj oczywistych operacji. Testy uruchamiaj na żądanie, w zakresie zmiany.

W badaniach klasyfikacyjnych używaj `freeze_cases`, `classification_cases` i `prepare_input`. Parametry wariantu i jawne wywołanie modelu pozostają w notebooku. `run_session` zapisuje cykl życia, a `training_session` łączy go z Ultralytics. Zachowuj natywne `results.csv`, `weights/`, wspólne `model.yaml`, `outcome.json` i osobne `evaluations/`. Historyczne karty obsługuje `experiments.py`.
