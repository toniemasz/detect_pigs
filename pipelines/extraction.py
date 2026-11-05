"""Wybór nagrań i uruchamianie lokalnej ekstrakcji."""


def run_extraction(*, mode, recording_ids, interval_seconds, allow_missing=False,
                   select_roi=True, use_saved_roi=False, overwrite=False):
    from pipelines.metadata import canonical_id, read_registry
    from pipelines.video import extract_frames, pending_recordings

    records = read_registry()
    if mode == 'selected':
        selected = list(dict.fromkeys(canonical_id(ident) for ident in recording_ids))
        unknown = [ident for ident in selected if ident not in records]
        if unknown:
            raise ValueError(f'Nieznane nagrania: {", ".join(unknown)}')
    elif mode == 'pending':
        selected = pending_recordings()
    elif mode == 'all':
        selected = list(records)
    else:
        raise ValueError("mode musi być 'selected', 'pending' albo 'all'")

    if not selected:
        print('Brak nagrań do ekstrakcji.')
    for ident in selected:
        print(extract_frames(ident, interval_seconds,
                             allow_missing=allow_missing,
                             select_roi=select_roi, use_saved_roi=use_saved_roi,
                             overwrite=overwrite))

