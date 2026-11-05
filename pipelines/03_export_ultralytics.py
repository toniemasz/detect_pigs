"""Zbuduj paczkę do ręcznego wysłania na Ultralytics Platform."""

# 'selected' — RECORDING_IDS; 'all' — ukończone ekstrakcje; 'pending' — jeszcze niewyeksportowane.
MODE = 'pending'
RECORDING_IDS = ['rec_0001']
# None nadaje nazwę z datą i godziną. Własna nazwa musi być nieużywana.
EXPORT_NAME = None

if __package__ in (None, ''):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    from pipelines.upload import run_export
    run_export(mode=MODE, recording_ids=RECORDING_IDS, name=EXPORT_NAME)
