"""Otwórz wspólny interfejs z kartą importu oznaczeń Ultralytics."""

# %% Import anotacji z Ultralytics
if __name__ == '__main__':
    from pathlib import Path
    import runpy

    runpy.run_path(str(Path(__file__).resolve().parents[1] / 'dane/02_extract_frames.py'), run_name='__main__')
