"""Eksport nieoznaczonych zdjęć we wspólnym interfejsie nagrań."""
import json
from pathlib import Path

from services import exports, frames


def render_export(records):
    import streamlit as st

    st.subheader('Eksport nieoznaczonych zdjęć')
    st.caption('Wybierz nagrania z ukończoną ekstrakcją. Paczka zawiera tylko zdjęcia '
               '„Do oznaczenia”; istniejące oznaczenia i potwierdzony brak świń są pomijane. '
               'Eksport korzysta z lokalnych klatek, bez odczytu filmów z chmury.')
    available = {}
    summary = []
    for ident, record in records.items():
        if not (frames.extraction_folder(ident) / 'extraction.json').is_file():
            continue
        try:
            if not frames.read_extraction(ident)['complete']:
                summary.append({'Nagranie': ident, 'Do oznaczenia': None, 'Status': 'Ekstrakcja nieukończona'})
                continue
            _, rows = exports.unannotated_frames(ident)
            if rows:
                available[ident] = len(rows)
            summary.append({'Nagranie': ident, 'Do oznaczenia': len(rows),
                            'Status': 'Gotowe do eksportu' if rows else 'Wszystkie zdjęcia oznaczone'})
        except (OSError, ValueError, KeyError, TypeError) as exc:
            summary.append({'Nagranie': ident, 'Do oznaczenia': None, 'Status': f'Błąd: {exc}'})
    if summary:
        st.dataframe(summary, hide_index=True, use_container_width=True)
    select_all = st.checkbox('Wybierz wszystkie nagrania z nieoznaczonymi zdjęciami',
                             disabled=not available, key='export_all')
    selected = st.multiselect(
        'Nagrania do eksportu', list(available), default=list(available) if select_all else [],
        format_func=lambda ident: f"{ident} — {Path(records[ident].get('filepath') or '').name} "
                                  f"({available[ident]} zdjęć)",
    )
    st.caption(f'Do wyeksportowania: {sum(available[ident] for ident in selected)} zdjęć.')
    name = st.text_input('Nazwa paczki (opcjonalnie)', help='Pusta nazwa zostanie nadana automatycznie.')
    if st.button('Eksportuj nieoznaczone zdjęcia', disabled=not selected, type='primary'):
        try:
            bar = st.progress(0.0, text='Sprawdzanie lokalnych klatek i oznaczeń…')
            with st.spinner('Tworzenie paczki do Ultralytics…'):
                destination = exports.export_recordings(
                    selected, name=name.strip() or None, only_unannotated=True,
                    progress=lambda current, total: bar.progress(
                        current / total, text=f'Pakowanie zdjęć: {current}/{total}',
                    ),
                )
            st.session_state.ultralytics_export = str(destination)
        except (OSError, ValueError, KeyError) as exc:
            st.error(f'Nie utworzono paczki: {exc}')
    elif not available:
        st.info('Brak ukończonych nagrań ze zdjęciami do oznaczenia.')
    if st.session_state.get('ultralytics_export'):
        try:
            folder = Path(st.session_state.ultralytics_export)
            manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
            st.success(f"Gotowa paczka: {folder.name} — {manifest['frame_count']} zdjęć.")
            st.caption(f'Zapisano w: {folder}')
            with (folder / 'images.zip').open('rb') as archive:
                st.download_button('Pobierz ZIP do Ultralytics', archive,
                                   file_name=f'{folder.name}_images.zip', mime='application/zip')
            st.caption('Na platformę wgraj ZIP. Folder paczki z manifestem zachowaj do późniejszego importu. '
                       'Samo wyeksportowanie zdjęcia nie zmienia jego statusu na oznaczone.')
        except (OSError, ValueError, KeyError) as exc:
            st.error(f'Nie można odczytać gotowej paczki: {exc}')


if __name__ == '__main__':
    import runpy

    runpy.run_path(str(Path(__file__).resolve().parents[1] / 'dane/02_extract_frames.py'), run_name='__main__')
