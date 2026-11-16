"""Wybór pliku i potwierdzenie użytkownika; logika importu pozostaje w serwisie."""
from pathlib import Path
from services import annotations
from services.errors import BatchOperationError

def choose_source():
    import subprocess
    result = subprocess.run(['osascript', '-e',
        'POSIX path of (choose file with prompt "Wybierz eksport Ultralytics (.ndjson lub .zip)")'],
        capture_output=True, text=True)
    if result.returncode:
        if '(-128)' in result.stderr:
            return None
        raise RuntimeError(result.stderr.strip())
    return Path(result.stdout.strip())

def confirm_annotations():
    import subprocess
    result = subprocess.run(['osascript', '-e',
        'display dialog "Czy wszystkie importowane ramki zostały ręcznie sprawdzone i zatwierdzone? '
        'Nie importuj surowych predykcji modelu." buttons {"Anuluj", "Potwierdzam"} '
        'default button "Anuluj" cancel button "Anuluj"'], capture_output=True, text=True)
    if result.returncode and '(-128)' not in result.stderr:
        raise RuntimeError(result.stderr.strip())
    return result.returncode == 0


def show_report(report):
    destination = report['report_path']
    print('\nIMPORT ULTRALYTICS')
    names = {'added': 'Dodane zdjęcia (nowe etykiety)', 'duplicates': 'Pominięte duplikaty',
             'conflicts': 'Konflikty', 'unannotated': 'Bez anotacji', 'invalid': 'Błędne / niezatwierdzone',
             'total_labeled': 'Łącznie oznaczonych', 'total_boxes': 'Łącznie bounding boxów',
             'invalid_existing': 'Błędne istniejące etykiety'}
    for ident, stats in report['recordings'].items():
        print(f'\nNagranie: {ident}')
        for key, title in names.items():
            print(f'{title}: {stats[key]}')
    for entry in report['details']:
        counts = ''
        if entry['status'] in ('duplicate', 'conflict'):
            counts = f" istniejące ramki: {entry.get('existing_boxes')}; importowane: {entry.get('imported_boxes', '—')}"
        print(f"{entry['status']}: {entry['source']} — {entry['reason']}{counts}")
    print(f'Raport: {destination}')


def render_import():
    import hashlib
    import json
    from zipfile import BadZipFile

    import streamlit as st
    import yaml

    from configs import settings
    from services.io import write_new

    st.subheader('Import oznaczeń z Ultralytics')
    st.caption('Wgraj plik NDJSON pobrany z Ultralytics Platform lub ZIP w formacie YOLO '
               '(labels oraz data.yaml z klasą 0: pig). Zdjęcia są dopasowywane po nazwach '
               'do lokalnych klatek i zachowanego manifestu eksportu.')
    with st.form('ultralytics_import'):
        upload = st.file_uploader('Przeciągnij plik z oznaczeniami', type=['ndjson', 'zip'])
        confirmed = st.checkbox('Potwierdzam, że importowane oznaczenia zostały ręcznie sprawdzone.')
        submitted = st.form_submit_button('Importuj oznaczenia', type='primary')
    if submitted:
        if upload is None:
            st.warning('Wybierz plik NDJSON lub ZIP.')
        elif not confirmed:
            st.warning('Potwierdź sprawdzenie oznaczeń przed importem.')
        else:
            st.session_state.pop('ultralytics_import_report', None)
            st.session_state.pop('ultralytics_import_error', None)
            try:
                content = upload.getvalue()
                source = settings.DATA / 'imports' / 'uploads' / (
                    hashlib.sha256(content).hexdigest() + Path(upload.name).suffix.lower()
                )
                source.parent.mkdir(parents=True, exist_ok=True)
                write_new(source, content)
                with st.spinner('Sprawdzanie powiązań i zapisywanie lokalnych etykiet…'):
                    report = annotations.import_annotations(source, confirmed=True)
                st.session_state.ultralytics_import_report = report
            except BatchOperationError as exc:
                st.session_state.ultralytics_import_report = exc.report
                st.session_state.ultralytics_import_error = str(exc)
            except (OSError, ValueError, KeyError, BadZipFile, yaml.YAMLError, RuntimeError) as exc:
                st.session_state.ultralytics_import_error = str(exc)
            st.rerun()
    if st.session_state.get('ultralytics_import_error'):
        st.error(st.session_state.ultralytics_import_error)
    report = st.session_state.get('ultralytics_import_report')
    if report is not None:
        added = sum(stats.get('added', 0) for stats in report['recordings'].values())
        if added:
            st.success(f'Dodano oznaczenia do {added} zdjęć. Statusy zdjęć zostały odświeżone.')
        else:
            st.info('Nie dodano nowych etykiet. Sprawdź duplikaty, pominięte zdjęcia i ewentualne błędy.')
        summary = [
            {'Nagranie': ident, 'Dodane': stats.get('added', 0),
             'Duplikaty': stats.get('duplicates', 0), 'Konflikty': stats.get('conflicts', 0),
             'Bez oznaczeń': stats.get('unannotated', 0),
             'Błędne': stats.get('invalid', 0) + stats.get('invalid_existing', 0),
             'Łącznie z ramkami': stats.get('total_labeled', 0)}
            for ident, stats in report['recordings'].items()
        ]
        if summary:
            st.dataframe(summary, hide_index=True, use_container_width=True)
        if report['details']:
            with st.expander('Szczegóły importu'):
                st.dataframe(report['details'], hide_index=True, use_container_width=True)
        st.caption(f"Raport zapisano w: {report['report_path']}")
        st.download_button('Pobierz raport importu', json.dumps(report, ensure_ascii=False, indent=2),
                           file_name='raport_importu.json', mime='application/json')
    st.caption('Etykiety trafiają do data/frames/<nagranie>/labels/<klatka>.txt. '
               'Identyczne oznaczenia są pomijane, a różne istniejące oznaczenia zgłaszane jako konflikt. '
               'Puste wpisy z pliku nie są traktowane jako potwierdzenie braku świń. '
               'Import nie pobiera filmów ani zdjęć z adresów zapisanych w NDJSON.')



def import_from_dialog():
    source = choose_source()
    if source is None or not confirm_annotations():
        print('Import anulowany; nic nie zapisano.')
        return None
    try:
        report = annotations.import_annotations(source, confirmed=True)
    except BatchOperationError as exc:
        show_report(exc.report)
        raise
    show_report(report)
    return report
