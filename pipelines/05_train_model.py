"""Wybierz nagrania i parametry; trening dopiero po potwierdzeniu w oknie."""
if __package__ in (None, ''):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# %% Trening modelu YOLO
if __name__ == '__main__':
    from pipelines.training import train_from_dialog
    train_from_dialog()
