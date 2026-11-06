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
