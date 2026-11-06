"""Etap 1: wykryj filmy i uzupełnij metadane w Streamlit.

Uruchom Run w PyCharm albo: python pipelines/01_metadata.py.
"""


def render_metadata():
    from pathlib import Path
    import streamlit as st
    from services.recordings import TEXT_FIELDS, read_registry, update_metadata, missing_fields
    from services.recordings import discover_recordings
    from services.errors import BatchOperationError
    LABELS = {'recording_date': 'Data (RRRR-MM-DD)', 'farm': 'Gospodarstwo',
              'building': 'Budynek', 'pen': 'Kojec', 'camera': 'Kamera',
              'camera_position': 'Położenie kamery', 'recording_type': 'Typ nagrania',
              'description': 'Opis / uwagi'}
    st.set_page_config(page_title='Nagrania i klatki', layout='wide')
    st.title('Nagrania — metadane')
    st.caption('Wrzuć filmy do data/videos. Braki pozostają null. Jeden zapisujący proces naraz.')
    try:
        refresh = st.button('Wczytaj nowe nagrania / odśwież')
        if 'discovery' not in st.session_state:
            st.session_state.discovery = {'added': [], 'errors': [], 'missing_sources': []}
        if refresh:
            try:
                st.session_state.discovery = discover_recordings()
            except BatchOperationError as exc:
                st.session_state.discovery = exc.report
                st.error(str(exc))
            st.session_state.registry_snapshot = read_registry()
            st.session_state.editor_version = st.session_state.get('editor_version', 0) + 1
        elif 'registry_snapshot' not in st.session_state:
            try:
                st.session_state.registry_snapshot = read_registry()
            except FileNotFoundError:
                st.info('Brak rejestru. Kliknij „Wczytaj nowe nagrania / odśwież”, aby wykryć filmy.')
                return
            st.session_state.editor_version = 1
        for error in st.session_state.discovery['errors']:
            st.error(error)
        if st.session_state.discovery['missing_sources']:
            st.warning('Brak plików źródłowych: ' + ', '.join(st.session_state.discovery['missing_sources']))
        original = st.session_state.registry_snapshot
        only_missing = st.checkbox('Tylko nagrania z brakami', value=True)
        query = st.text_input('Szukaj ID, nazwy pliku lub lokalizacji').casefold()
        rows = []
        for ident, row in original.items():
            missing = missing_fields(row)
            item = {'ID': ident, 'plik': Path(row['filepath']).name if row.get('filepath') else None,
                    'liczba świń': row.get('pig_count'), 'kojec': row.get('pen'),
                    'braki': ', '.join(missing)}
            if (not only_missing or missing) and query in str(item).casefold():
                rows.append(item)
        st.dataframe(rows, use_container_width=True)
        if rows:
            ident = st.selectbox('Nagranie do edycji', [row['ID'] for row in rows])
            row = original[ident]
            with st.form(f'edit_{ident}_{st.session_state.editor_version}'):
                values = {f: st.text_input(LABELS[f], value=row.get(f) or '') for f in TEXT_FIELDS}
                count = st.text_input('Rzeczywista liczba świń w nagraniu (puste = brak)',
                                     value='' if row.get('pig_count') is None else str(row['pig_count']))
                submitted = st.form_submit_button('Zapisz metadane z backupem')
            if submitted:
                updated = update_metadata(ident, values, count, expected=original)
                st.session_state.registry_snapshot = updated
                st.session_state.editor_version += 1
                st.rerun()
            with st.expander('Parametry źródła i zapisane ROI'):
                st.json({k: v for k, v in row.items() if k not in TEXT_FIELDS})
    except (OSError, ValueError, KeyError) as exc:
        st.error(str(exc))


if __name__ == '__main__':
    import importlib.util
    from pathlib import Path
    import subprocess
    import sys
    if importlib.util.find_spec('streamlit') is None:
        raise SystemExit('Brak Streamlit. W katalogu projektu uruchom: python -m pip install -e .')
    from streamlit.runtime.scriptrunner import get_script_run_ctx
    if get_script_run_ctx(suppress_warning=True) is None:
        raise SystemExit(subprocess.call([
            sys.executable, '-m', 'streamlit', 'run', str(Path(__file__).resolve()), *sys.argv[1:]
        ]))
    render_metadata()
