"""Etap 2: wybór nagrań, ekstrakcja i podgląd klatek w Streamlit.

Uruchom Run w PyCharm albo: python pipelines/dane/02_extract_frames.py.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from queue import Empty, SimpleQueue
import subprocess
import sys
import time

from configs import settings
from services import frames, recordings


def recording_folders(ident, record):
    folder = frames.extraction_folder(ident)
    legacy = settings.DATA / 'frames' / (record.get('legacy_recording_id') or ident)
    folders = [folder]
    # Na macOS nazwy REC_… i rec_… mogą wskazywać ten sam folder.
    if legacy != folder and legacy.exists() and (not folder.exists() or not legacy.samefile(folder)):
        folders.append(legacy)
    return folders


def extraction_status(ident, record):
    for folder in recording_folders(ident, record):
        if folder.exists() and any(folder.iterdir()):
            manifest = folder / 'extraction.json'
            if manifest.is_file():
                plan = json.loads(manifest.read_text(encoding='utf-8'))
                return 'Ekstrakcja ukończona' if plan['complete'] else 'Ekstrakcja nieukończona'
            return 'Istnieją pliki ekstrakcji'
    if record.get('extraction_completed'):
        return 'Ekstrakcja zapisana w rejestrze'
    missing = recordings.missing_fields(record)
    if missing:
        return 'Brak metadanych: ' + ', '.join(missing)
    if not record.get('filepath'):
        return 'Brak ścieżki nagrania'
    return 'Gotowe do ekstrakcji'


@contextmanager
def download_with_progress(ident, bar, stage, details):
    """Odświeżaj interfejs również wtedy, gdy chmura blokuje otwarcie pliku."""
    events = SimpleQueue()
    started = last_data = time.monotonic()
    copied = total = 0
    waiting_message = ''
    bar.progress(0.0, text=f'{ident}: oczekiwanie na dane nagrania…')
    # Executor kończy pracę przed usunięciem kopii. Pobieramy tylko jedno nagranie.
    with ExitStack() as files, ThreadPoolExecutor(max_workers=1) as worker:
        download = worker.submit(
            files.enter_context,
            frames.downloaded_source(
                ident, progress=lambda current, size: events.put(('progress', current, size)),
                waiting=lambda message: events.put(('waiting', message)),
            ),
        )
        while True:
            finished = download.done()
            while True:
                try:
                    event = events.get_nowait()
                except Empty:
                    break
                if event[0] == 'progress':
                    if event[1] > copied:
                        last_data = time.monotonic()
                        waiting_message = ''
                    copied, total = event[1:]
                    bar.progress(copied / total,
                                 text=f'Pobieranie {ident}: {copied / total:.1%} · '
                                      f'{copied / 1_000_000:.1f} / {total / 1_000_000:.1f} MB')
                else:
                    waiting_message = event[1]
            elapsed = time.monotonic() - started
            idle = time.monotonic() - last_data
            details.caption(f'Czas pobierania: {int(elapsed // 60):02d}:{int(elapsed % 60):02d} · '
                            f'Średnia szybkość odczytu: {copied / max(elapsed, 0.01) / 1_000_000:.1f} MB/s')
            if finished:
                source = download.result()
                break
            if waiting_message or idle >= 2:
                stage.info(f'{ident}: oczekiwanie na dane ({int(idle)} s bez postępu). '
                           'Pozostałe nagrania czekają. '
                           + (waiting_message or 'Chmura nie udostępniła jeszcze kolejnych bajtów.'))
            else:
                stage.info(f'{ident}: pobieranie bieżącego nagrania. Pozostałe nagrania czekają.')
            time.sleep(0.5)
        yield source


def process_recordings(selected, interval):
    import cv2
    import streamlit as st

    results = []
    queue = st.progress(0.0, text=f'Nagrania: 0/{len(selected)}')
    stage = st.empty()
    download_bar = st.progress(0.0, text='Pobieranie: oczekiwanie na pierwsze nagranie…')
    download_details = st.empty()
    st.caption('Procent oznacza część pliku odczytaną do kopii lokalnej. '
               'Jeśli OneDrive wstrzymuje odczyt do zakończenia pobierania, widoczny jest czas oczekiwania.')
    progress = st.empty()
    for number, ident in enumerate(selected, 1):
        try:
            record = recordings.read_registry()[ident]
            status = extraction_status(ident, record)
            if status != 'Gotowe do ekstrakcji':
                raise ValueError(status)
            stage.info(f'{ident} — nagranie {number}/{len(selected)}: pobieranie całego pliku…')
            progress.empty()

            def extraction_progress(current, total, saved):
                progress.progress(current / total,
                                  text=f'Klatki filmu: {current}/{total} · Zapisane zdjęcia: {saved}')
                if current == total:
                    stage.info(f'{ident}: sprawdzanie zapisanych zdjęć i metadanych…')

            with st.spinner(f'{ident}: trwa przetwarzanie nagrania…'):
                with download_with_progress(ident, download_bar, stage, download_details) as source:
                    stage.info(f'{ident}: wybierz ROI w osobnym oknie i zatwierdź. '
                               'Możesz wybrać prostokąt, wielokąt lub cały kadr.')
                    # OpenCV na macOS wymaga głównego wątku, a Streamlit pracuje w wątku skryptu.
                    roi_path = source.parent / 'roi.json'
                    selection = subprocess.run(
                        [sys.executable, str(Path(__file__).resolve()), '--select-roi',
                         str(source), ident, str(roi_path)], capture_output=True, text=True,
                        cwd=settings.ROOT,
                    )
                    if selection.returncode:
                        raise RuntimeError(selection.stderr.strip() or 'Nie udało się wybrać ROI.')
                    geometry = json.loads(roi_path.read_text(encoding='utf-8'))
                    stage.info(f'{ident}: przygotowanie ekstrakcji…')
                    progress.progress(0.0, text='Sprawdzanie źródła i parametrów…')
                    result = frames.extract_frames(
                        ident, interval, **geometry, source_path=source, progress=extraction_progress,
                    )
            results.append({'Nagranie': ident, 'Wynik': 'Gotowe',
                            'Informacja': f"Zapisano {result['frames']} zdjęć."})
        except (OSError, ValueError, RuntimeError, KeyError, cv2.error) as exc:
            message = f'{ident}: {exc}'
            st.error(message)
            results.append({'Nagranie': ident, 'Wynik': 'Błąd', 'Informacja': str(exc)})
            results.extend(
                {'Nagranie': pending, 'Wynik': 'Nie rozpoczęto',
                 'Informacja': f'Kolejka zatrzymana po błędzie {ident}; nie wywołano pobierania.'}
                for pending in selected[number:]
            )
            break
        queue.progress(number / len(selected), text=f'Obsłużone nagrania: {number}/{len(selected)}')
    st.session_state.extraction_results = results
    st.rerun()


def render_preview(records, statuses):
    import streamlit as st

    from services.annotations import annotation_status

    existing = [ident for ident, record in records.items()
                if record.get('extraction_completed') or any(
                    folder.exists() and any(folder.iterdir())
                    for folder in recording_folders(ident, record))]
    if not existing:
        st.info('Brak wyodrębnionych klatek.')
        return
    ident = st.selectbox('Nagranie z ekstrakcją', existing,
                         format_func=lambda key: f"{key} — {Path(records[key].get('filepath') or '').name}")
    st.caption(statuses[ident])
    rows = []
    images = {}
    for folder in recording_folders(ident, records[ident]):
        for image in sorted(folder.glob('*.jpg')):
            error = ''
            try:
                metadata = json.loads(image.with_suffix('.json').read_text(encoding='utf-8'))
                status, detail = annotation_status(image, metadata)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                status, detail, error = 'Błąd danych', str(exc), str(exc)
            name = f'{folder.name}/{image.name}'
            images[name] = image
            rows.append({'Zdjęcie': name, 'Status': status, 'Szczegóły': detail, 'Błąd': error})
    if not rows:
        st.warning('Ekstrakcja jest zapisana, ale nie znaleziono zdjęć w folderze nagrania.')
        return
    summary = st.columns(3)
    summary[0].metric('Zdjęcia', len(rows))
    summary[1].metric('Oznaczone', sum(row['Status'] == 'Oznaczone' for row in rows))
    summary[2].metric('Do oznaczenia', sum(row['Status'] == 'Do oznaczenia' for row in rows))
    st.caption('Status dotyczy lokalnych oznaczeń świń. Pusta etykieta bez potwierdzenia braku świń '
               'oznacza „Do oznaczenia”. Oznaczenia wykonujesz w dotychczasowym etapie 04.')
    choice = st.radio('Pokaż zdjęcia', ['Wszystkie', 'Do oznaczenia', 'Oznaczone', 'Błąd danych'], horizontal=True)
    visible = [row for row in rows if choice == 'Wszystkie' or row['Status'] == choice]
    if not visible:
        st.info('Brak zdjęć w tej grupie.')
        return
    st.dataframe([{key: row[key] for key in ('Zdjęcie', 'Status', 'Szczegóły')} for row in visible],
                 hide_index=True, use_container_width=True)
    names = [row['Zdjęcie'] for row in visible]
    selected = st.selectbox('Podgląd zdjęcia', names)
    row = visible[names.index(selected)]
    if row['Błąd']:
        st.error(row['Błąd'])
    st.image(str(images[selected]), caption=f"{row['Status']} · {row['Szczegóły']}", width=900)


def render_extraction():
    from importlib import import_module

    import streamlit as st

    from pipelines.anotacje.import_dialog import render_import

    st.set_page_config(page_title='Nagrania i oznaczenia', layout='wide')
    st.title('Nagrania i oznaczenia')
    st.caption('Lista i podgląd korzystają wyłącznie z lokalnych metadanych, zdjęć i oznaczeń. '
               'Plik nagrania jest odczytywany dopiero po kliknięciu „Przetwórz”, gdy nadejdzie jego kolej.')
    st.button('Odśwież listę')
    try:
        records = recordings.read_registry()
    except (OSError, ValueError) as exc:
        st.error(str(exc))
        return
    statuses = {}
    for ident, record in records.items():
        try:
            statuses[ident] = extraction_status(ident, record)
        except (OSError, ValueError, KeyError) as exc:
            statuses[ident] = f'Błąd danych ekstrakcji: {exc}'
    extract_tab, preview_tab, export_tab, import_tab = st.tabs([
        'Nowa ekstrakcja', 'Zdjęcia i oznaczenia', 'Eksport do Ultralytics', 'Import oznaczeń',
    ])
    with import_tab:
        render_import()
    with export_tab:
        import_module('pipelines.anotacje.03_export_ultralytics').render_export(records)
    with extract_tab:
        eligible = [ident for ident in records if statuses[ident] == 'Gotowe do ekstrakcji']
        st.caption(f'Gotowe do ekstrakcji: {len(eligible)} z {len(records)} nagrań.')
        if st.session_state.get('extraction_results'):
            results = st.session_state.extraction_results
            if any(row['Wynik'] == 'Błąd' for row in results):
                st.warning('Kolejka zatrzymana po błędzie. Kolejne nagrania nie zostały rozpoczęte.')
            else:
                st.success('Wybrane nagrania zostały przetworzone.')
            st.dataframe(results, hide_index=True, use_container_width=True)
        with st.form('extraction'):
            selected = st.multiselect(
                'Wybierz nagranie lub nagrania', eligible,
                format_func=lambda key: f"{key} — {Path(records[key]['filepath']).name}",
            )
            interval = st.number_input('Zdjęcie co ile sekund', min_value=0.01, value=3.0, step=0.5)
            st.caption('Nagrania są pobierane i przetwarzane pojedynczo, w kolejności wyboru. '
                       'Następne pobranie zaczyna się dopiero po zakończeniu poprzedniej ekstrakcji. '
                       'Przed wyborem ROI cały film zostanie pobrany do pliku tymczasowego. '
                       'Potrzebne jest wolne miejsce na jedno nagranie; kopia jest usuwana po jego przetworzeniu.')
            submitted = st.form_submit_button('Przetwórz', disabled=not eligible, type='primary')
        if submitted:
            if selected:
                process_recordings(selected, interval)
            else:
                st.warning('Wybierz co najmniej jedno nagranie.')
        if not eligible:
            st.info('Nie ma nagrań gotowych do nowej ekstrakcji.')
        st.dataframe([
            {'Nagranie': ident, 'Plik': Path(record.get('filepath') or '').name, 'Status': statuses[ident]}
            for ident, record in records.items()
        ], hide_index=True, use_container_width=True)
        st.caption('Nagrania z brakującymi metadanymi lub istniejącą ekstrakcją są niedostępne do wyboru. '
                   'Dotyczy to także ekstrakcji przerwanych — ich wznowienie pozostaje osobną operacją.')
    with preview_tab:
        try:
            render_preview(records, statuses)
        except (OSError, ValueError, KeyError) as exc:
            st.error(f'Nie można wczytać podglądu: {exc}')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--select-roi']:
        from pipelines.dane.roi import select_video_roi

        try:
            selection = select_video_roi(Path(sys.argv[2]), sys.argv[3])
            geometry = selection if isinstance(selection, dict) else {'roi': selection}
            Path(sys.argv[4]).write_text(json.dumps(geometry), encoding='utf-8')
        except (OSError, ValueError, RuntimeError) as exc:
            raise SystemExit(str(exc)) from None
    else:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        if get_script_run_ctx(suppress_warning=True) is None:
            raise SystemExit(subprocess.call([
                sys.executable, '-m', 'streamlit', 'run', str(Path(__file__).resolve()),
                '--server.fileWatcherType', 'none', *sys.argv[1:],
            ]))
        render_extraction()
