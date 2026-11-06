"""Wybierz ROI i wyodrębnij klatki wskazanych nagrań."""
RECORDING_IDS = ['rec_0001']
INTERVAL_SECONDS = 3

# %% Nowa ekstrakcja; istniejące klatki wymagają jawnego wznowienia lub odtworzenia.
if __name__ == '__main__':
    from services import recordings, frames
    from services.io import absolute
    from pipelines.roi import select_video_roi
    records = recordings.read_registry()
    for ident in RECORDING_IDS:
        if ident not in records:
            raise ValueError(f'Nieznane nagranie: {ident}')
        selection = select_video_roi(absolute(records[ident]['filepath']), ident)
        geometry = selection if isinstance(selection, dict) else {'roi': selection}
        print(frames.extract_frames(ident, INTERVAL_SECONDS, **geometry))

# Wznowienie: frames.resume_extraction('rec_0001')
# Odtworzenie po wyborze ROI: frames.rebuild_extraction('rec_0001', INTERVAL_SECONDS, **geometry)
# Bez ROI: frames.extract_frames('rec_0001', INTERVAL_SECONDS)
# Lista nieukończonych: frames.pending_recordings(); wszystkie ID: recordings.read_registry().keys()
