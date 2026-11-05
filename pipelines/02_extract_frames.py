"""JPG + JSON lokalnie. Nie uruchamia modeli ani usług."""

# 'selected' — RECORDING_IDS; 'pending' — bez ukończonej ekstrakcji; 'all' — wszystkie.
MODE = 'pending'
RECORDING_IDS = ['rec_0001']
INTERVAL_SECONDS = 3
ALLOW_MISSING = False  # Pozwól zachować brakujące metadane jako null.
SELECT_ROI = True  # Prostokąt: przeciągnij; P: wielokąt; Enter: zapisz; Esc: anuluj.
USE_SAVED_ROI = False  # Przy SELECT_ROI = False: True używa zapisanego ROI, False całego kadru.

# UWAGA: usuwa cały data/frames/<rec_ID> dla wybranych nagrań i tworzy go od nowa.
# Nie usuwa filmów źródłowych ani wcześniejszych eksportów.
# False wznawia przerwaną ekstrakcję; ukończone nagrania pozostawia bez zmian.
OVERWRITE = True

if __package__ in (None, ''):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


if __name__ == '__main__':
    from pipelines.extraction import run_extraction
    run_extraction(mode=MODE, recording_ids=RECORDING_IDS,
                   interval_seconds=INTERVAL_SECONDS, allow_missing=ALLOW_MISSING,
                   select_roi=SELECT_ROI, use_saved_roi=USE_SAVED_ROI, overwrite=OVERWRITE)
