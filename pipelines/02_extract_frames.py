"""Wybierz ROI i wyodrębnij klatki wskazanych nagrań."""
RECORDING_IDS = ['rec_0001']
INTERVAL_SECONDS = 3


def show_progress(current, total, saved):
    fraction = current / total
    filled = int(30 * fraction)
    bar = '#' * filled + '-' * (30 - filled)
    print(f'\r[{bar}] {fraction:6.1%} | klatki filmu: {current}/{total} '
          f'| pozostało: {total - current} | zapisane JPG: {saved}', end='', flush=True)


# %% Nowa ekstrakcja; istniejące klatki wymagają jawnego wznowienia lub odtworzenia.
if __name__ == '__main__':
    from services import recordings, frames
    from services.io import absolute
    from pipelines.roi import select_video_roi
    records = recordings.read_registry()
    for number, ident in enumerate(RECORDING_IDS, 1):
        if ident not in records:
            raise ValueError(f'Nieznane nagranie: {ident}')
        folder = frames.extraction_folder(ident)
        if folder.exists() and any(folder.iterdir()):
            raise FileExistsError(f'{ident}: klatki już istnieją. Wybierz inne nagranie lub jawne wznowienie.')
        print(f'\nFilm {number}/{len(RECORDING_IDS)} — {ident}. '
              f'Po nim pozostanie: {len(RECORDING_IDS) - number}.', flush=True)
        source = absolute(records[ident]['filepath'])
        print(f'Otwieranie {source.name} i wybór ROI. Odczyt z chmury może potrwać.', flush=True)
        selection = select_video_roi(source, ident)
        geometry = selection if isinstance(selection, dict) else {'roi': selection}
        print('Sprawdzanie źródła i przygotowanie ekstrakcji…', flush=True)
        try:
            result = frames.extract_frames(ident, INTERVAL_SECONDS, **geometry, progress=show_progress)
        finally:
            print()
        print(f"Zakończono {ident}: {result['frames']} zdjęć. "
              f'Pozostało filmów: {len(RECORDING_IDS) - number}.', flush=True)

# Wznowienie: frames.resume_extraction('rec_0001', progress=show_progress)
# Odtworzenie po wyborze ROI: frames.rebuild_extraction('rec_0001', INTERVAL_SECONDS, **geometry)
# Bez ROI: frames.extract_frames('rec_0001', INTERVAL_SECONDS)
# Lista nieukończonych: frames.pending_recordings(); wszystkie ID: recordings.read_registry().keys()
