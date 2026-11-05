"""Wybierz eksport Platform i zaimportuj ręcznie zatwierdzone ramki."""
if __package__ in (None, ''):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# %% Import anotacji z Ultralytics
if __name__ == '__main__':
    from pipelines.import_ultralytics import import_annotations
    import_annotations()
