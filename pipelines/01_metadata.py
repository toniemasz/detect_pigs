
"""Etap 1: wykryj filmy i uzupełnij metadane w Streamlit.

Uruchom Run w PyCharm albo: python pipelines/01_metadata.py.
"""


def render_metadata():
    from pathlib import Path

    import streamlit as st

    from configs import settings
    from services.recordings import (
        TEXT_FIELDS,
        discover_recordings,
        missing_fields,
        read_registry,
        update_metadata,
        write_registry,
    )
    from services.errors import BatchOperationError

    LABELS = {
        'recording_date': 'Data (RRRR-MM-DD)',
        'farm': 'Gospodarstwo',
        'building': 'Budynek',
        'pen': 'Kojec',
        'camera': 'Kamera',
        'camera_position': 'Położenie kamery',
        'recording_type': 'Typ nagrania',
        'description': 'Opis / uwagi',
    }

    st.set_page_config(
        page_title='Nagrania i klatki',
        layout='wide',
    )

    st.title('Nagrania — metadane')

    videos = settings.DATA / 'videos'
    st.caption(f'Folder nagrań: {videos.resolve()}')

    cloud = (
        videos.is_symlink()
        and videos.resolve() == settings.CLOUD_VIDEOS
    )

    if cloud:
        if settings.CLOUD_VIDEOS.is_mount():
            st.caption(
                'OneDrive przez rclone: tylko odczyt.'
            )
        else:
            st.warning(
                'Filmy odłączone. Zapisane metadane '
                'można nadal przeglądać i edytować.'
            )
    else:
        st.info(
            'Nagrania są wykrywane po nazwie i atrybutach pliku. '
            'Odświeżanie nie otwiera filmów ani nie wymusza '
            'ich pobierania z OneDrive.'
        )

    st.caption(
        'FPS, rozdzielczość, czas trwania i liczba klatek '
        'nowych filmów są odczytywane dopiero podczas '
        'ekstrakcji lub predykcji.'
    )

    if 'discovery' not in st.session_state:
        st.session_state.discovery = {
            'added': [],
            'errors': [],
            'missing_sources': [],
        }

    if 'suppressed_suggestions' not in st.session_state:
        st.session_state.suppressed_suggestions = set()

    if 'editor_version' not in st.session_state:
        st.session_state.editor_version = 1

    if 'notice' in st.session_state:
        st.success(st.session_state.pop('notice'))

    try:
        refresh = st.button(
            'Wczytaj nowe nagrania / odśwież'
        )

        if refresh:
            try:
                with st.spinner(
                    'Sprawdzanie nazw i atrybutów plików…'
                ):
                    st.session_state.discovery = (
                        discover_recordings()
                    )
            except BatchOperationError as exc:
                st.session_state.discovery = exc.report
                st.error(str(exc))
            except (OSError, ValueError) as exc:
                st.error(str(exc))

            st.session_state.registry_snapshot = (
                read_registry()
            )
            st.session_state.editor_version += 1

        elif 'registry_snapshot' not in st.session_state:
            try:
                st.session_state.registry_snapshot = (
                    read_registry()
                )
            except FileNotFoundError:
                st.info(
                    'Brak rejestru. Kliknij „Wczytaj nowe '
                    'nagrania / odśwież”.'
                )
                return

        for error in st.session_state.discovery['errors']:
            st.error(error)

        missing_sources = (
            st.session_state.discovery['missing_sources']
        )

        if missing_sources:
            st.warning(
                'Brak plików źródłowych: '
                + ', '.join(missing_sources)
            )

        original = st.session_state.registry_snapshot

        incomplete = {
            ident
            for ident, row in original.items()
            if missing_fields(row)
        }

        summary = st.columns(3)

        summary[0].metric(
            'Wszystkie nagrania',
            len(original),
        )
        summary[1].metric(
            'Do uzupełnienia',
            len(incomplete),
        )
        summary[2].metric(
            'Uzupełnione',
            len(original) - len(incomplete),
        )

        group = st.radio(
            'Pokaż nagrania',
            [
                'Do uzupełnienia',
                'Uzupełnione',
                'Wszystkie',
            ],
            horizontal=True,
        )

        query = st.text_input(
            'Szukaj ID, nazwy pliku lub lokalizacji'
        ).casefold()

        rows = []

        for ident, row in original.items():
            missing = missing_fields(row)

            item = {
                'ID': ident,
                'Plik': (
                    Path(row['filepath']).name
                    if row.get('filepath')
                    else None
                ),
                'Status': (
                    'Do uzupełnienia'
                    if missing
                    else 'Uzupełnione'
                ),
                **{
                    LABELS[field]: row.get(field)
                    for field in TEXT_FIELDS
                },
                'Liczba świń': row.get('pig_count'),
                'Brakujące pola': ', '.join(
                    LABELS.get(field, 'Liczba świń')
                    for field in missing
                ),
            }

            if (
                group == 'Wszystkie'
                or item['Status'] == group
            ) and query in str(item).casefold():
                rows.append(item)

        st.dataframe(rows, width='stretch')

        if not rows:
            st.info(
                'Brak nagrań w wybranej grupie '
                'lub pasujących do wyszukiwania.'
            )
            return

        ident = st.selectbox(
            'Nagranie do edycji',
            [row['ID'] for row in rows],
        )

        row = original[ident]

        st.caption(
            f"{ident} — "
            f"{'do uzupełnienia' if ident in incomplete else 'metadane uzupełnione'}"
        )

        ordered = sorted(
            original,
            key=lambda key: int(key.split('_')[1]),
        )

        previous = ordered[:ordered.index(ident)]

        suggested_id = next(
            (
                key
                for key in reversed(previous)
                if any(
                    original[key].get(field)
                    for field in TEXT_FIELDS
                )
                or original[key].get('pig_count') is not None
            ),
            None,
        )

        suppressed = st.session_state.suppressed_suggestions

        suggested = (
            original[suggested_id]
            if suggested_id and ident not in suppressed
            else {}
        )

        if suggested:
            st.caption(
                f'Proponowane wartości pochodzą z '
                f'nagrania {suggested_id}. '
                'Możesz je zmienić przed zapisaniem.'
            )

        if ident in suppressed and suggested_id:
            if st.button(
                'Włącz ponownie propozycje z poprzedniego nagrania'
            ):
                suppressed.discard(ident)
                st.session_state.editor_version += 1
                st.rerun()

        st.caption(
            'Zmiana metadanych nagrania nie aktualizuje '
            'historycznych metadanych wyodrębnionych klatek.'
        )

        with st.form(
            f'edit_{ident}_{st.session_state.editor_version}'
        ):
            values = {
                field: st.text_input(
                    LABELS[field],
                    value=(
                        row.get(field)
                        or suggested.get(field)
                        or ''
                    ),
                )
                for field in TEXT_FIELDS
            }

            count_value = row.get('pig_count')

            if count_value is None:
                count_value = suggested.get('pig_count')

            count = st.text_input(
                'Rzeczywista liczba świń w nagraniu '
                '(puste = brak)',
                value=(
                    ''
                    if count_value is None
                    else str(count_value)
                ),
            )

            submitted = st.form_submit_button(
                'Zapisz metadane z backupem'
            )

        if submitted:
            updated = update_metadata(
                ident,
                values,
                count,
                expected=original,
            )

            st.session_state.registry_snapshot = updated
            st.session_state.editor_version += 1
            suppressed.add(ident)
            st.session_state.notice = (
                f'Zapisano metadane {ident}.'
            )
            st.rerun()

        with st.expander(
            'Parametry źródła i zapisane ROI'
        ):
            st.json({
                key: value
                for key, value in row.items()
                if key not in TEXT_FIELDS
            })

        with st.expander('Usuwanie danych'):
            st.warning(
                'Operacje dotyczą tylko rejestru metadanych. '
                'Nie usuwają filmów, zdjęć ani adnotacji.'
            )

            operation = st.radio(
                'Co chcesz usunąć?',
                [
                    'Wyczyść metadane opisowe',
                    'Usuń nagranie z rejestru',
                ],
                key=f'delete_operation_{ident}',
            )

            if operation == 'Wyczyść metadane opisowe':
                st.caption(
                    'Usunięte zostaną pola opisowe i liczba '
                    'świń. ID, ścieżka filmu, parametry '
                    'techniczne i ROI pozostaną bez zmian.'
                )
            else:
                st.caption(
                    'Wpis zostanie usunięty z recordings.json. '
                    'Plik filmu pozostanie w OneDrive. '
                    'Przy następnym odświeżeniu może zostać '
                    'ponownie wykryty jako nowe nagranie.'
                )

            confirmed = st.checkbox(
                f'Potwierdzam operację dla {ident}',
                key=(
                    f'confirm_delete_{ident}_'
                    f'{st.session_state.editor_version}'
                ),
            )

            if st.button(
                'Wykonaj usunięcie',
                disabled=not confirmed,
                type='secondary',
            ):
                if operation == 'Wyczyść metadane opisowe':
                    updated = update_metadata(
                        ident,
                        {
                            field: ''
                            for field in TEXT_FIELDS
                        },
                        '',
                        expected=original,
                    )

                    st.session_state.registry_snapshot = updated
                    suppressed.add(ident)

                    st.session_state.notice = (
                        f'Wyczyszczono dane opisowe {ident}.'
                    )

                else:
                    alias = (
                        row.get('legacy_recording_id')
                        or ident
                    )

                    frames = settings.DATA / 'frames'

                    if any(
                        (frames / name).exists()
                        for name in {ident, alias}
                    ):
                        st.error(
                            'Nie można usunąć wpisu, ponieważ '
                            'istnieje folder wyodrębnionych '
                            'klatek tego nagrania. '
                            'Dane i powiązania pozostają bez zmian.'
                        )
                        st.stop()

                    updated = dict(original)
                    del updated[ident]

                    write_registry(
                        updated,
                        expected=original,
                    )

                    st.session_state.registry_snapshot = updated
                    suppressed.discard(ident)

                    st.session_state.notice = (
                        f'Usunięto {ident} z rejestru. '
                        'Film pozostał na dysku.'
                    )

                st.session_state.editor_version += 1
                st.rerun()

    except (OSError, ValueError, KeyError) as exc:
        st.error(str(exc))


if __name__ == '__main__':
    import importlib.util
    from pathlib import Path
    import subprocess
    import sys

    if importlib.util.find_spec('streamlit') is None:
        raise SystemExit(
            'Brak Streamlit. W katalogu projektu uruchom: '
            'python -m pip install -e .'
        )

    from streamlit.runtime.scriptrunner import (
        get_script_run_ctx,
    )

    if get_script_run_ctx(suppress_warning=True) is None:
        raise SystemExit(
            subprocess.call([
                sys.executable,
                '-m',
                'streamlit',
                'run',
                str(Path(__file__).resolve()),
                *sys.argv[1:],
            ])
        )

    render_metadata()
