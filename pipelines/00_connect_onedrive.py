"""Połącz źródła OneDrive tylko do odczytu, bez dyskowego cache filmów.

Pierwszy raz: python pipelines/00_connect_onedrive.py configure
Po zalogowaniu: Run lub python pipelines/00_connect_onedrive.py
Odłączenie: python pipelines/00_connect_onedrive.py disconnect
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
MOUNT = DATA / 'cloud_videos'
REMOTE = 'onedrive_pigs:wideo_rozpoznawanie_swin'
ACCESS = DATA / 'cloud_access'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', nargs='?', choices=('configure', 'connect', 'disconnect'), default='connect')
    action = parser.parse_args().action
    if action == 'disconnect':
        if MOUNT.is_mount():
            subprocess.run(['diskutil', 'unmount', str(MOUNT)], check=True)
        print('Odłączono filmy. Lokalne zdjęcia i metadane pozostają dostępne.')
        return

    binary = ROOT / '.tools/rclone'
    if not binary.is_file():
        installed = shutil.which('rclone')
        if not installed:
            raise FileNotFoundError('Zainstaluj oficjalne rclone dla macOS; instrukcja w README.md.')
        binary = Path(installed)
    ACCESS.mkdir(parents=True, exist_ok=True, mode=0o700)
    ACCESS.chmod(0o700)
    config = ACCESS / 'rclone.conf'
    command = [str(binary), '--config', str(config)]
    if action == 'configure':
        print('Wybierz n (nowe połączenie), jako nazwę wpisz: onedrive_pigs.\n'
              'W polu Storage wpisz dokładnie: onedrive (Microsoft OneDrive).\n'
              'Usługa opendrive jest inną usługą i nie zapewni dostępu do uczelnianego OneDrive.\n'
              'Konfiguracja poprosi o logowanie w przeglądarce. Nie udostępniaj pliku rclone.conf.', flush=True)
        try:
            subprocess.run(command + ['config', '--onedrive-access-scopes',
                                     'Files.Read Files.Read.All Sites.Read.All offline_access'], check=True)
        finally:
            if config.exists():
                config.chmod(0o600)
        return
    if not config.is_file():
        raise FileNotFoundError('Najpierw uruchom ten skrypt z argumentem configure i zaloguj się do OneDrive.')
    remote_name = REMOTE.split(':', 1)[0]
    configured = subprocess.run(command + [
        'listremotes', '--name', remote_name, '--type', 'onedrive', '--exact',
    ], check=True, capture_output=True, text=True)
    if remote_name + ':' not in configured.stdout.splitlines():
        raise ValueError(
            f'Brak połączenia {remote_name!r} typu onedrive w {config}.\n'
            'Uruchom: python pipelines/00_connect_onedrive.py configure\n'
            f'Wybierz n, nazwę {remote_name}, a w polu Storage wpisz dokładnie onedrive. '
            'Nie wybieraj opendrive. Istniejące wpisy konfiguracji możesz zachować.'
        )

    videos = DATA / 'videos'
    if videos.exists() and not videos.is_symlink():
        raise ValueError('data/videos jest zwykłym folderem. Nie przenoszę ani nie usuwam jego zawartości.')
    if MOUNT.is_mount():
        if videos.is_symlink() and videos.resolve() == MOUNT:
            print('Filmy są już podłączone przez rclone.')
            return
        raise ValueError('Punkt montowania jest zajęty. Odłącz go przed zmianą połączenia.')
    MOUNT.mkdir(parents=True, exist_ok=True)
    if MOUNT.is_symlink() or any(MOUNT.iterdir()):
        raise ValueError('data/cloud_videos musi być pustym, zwykłym folderem.')
    print('Łączenie z OneDrive tylko do odczytu, bez dyskowego cache filmów…', flush=True)
    mounted = subprocess.run(command + [
        'nfsmount', REMOTE, str(MOUNT), '--read-only', '--vfs-cache-mode', 'off',
        '--buffer-size', '16M', '--vfs-read-chunk-size', '16M',
        '--vfs-read-chunk-size-limit', '64M', '--vfs-case-insensitive',
        '--dir-cache-time', '5s', '--attr-timeout', '1s',
        '--daemon', '--daemon-wait', '10s', '--log-file', str(ACCESS / 'mount.log'),
    ])
    if mounted.returncode:
        raise OSError(f'Rclone nie podłączył filmów (kod {mounted.returncode}). '
                      f'Dotychczasowe dowiązanie nie zostało zmienione.\n'
                      f'Przyczyna jest w logu: {ACCESS / "mount.log"}')
    if not MOUNT.is_mount():
        raise OSError(f'Nie udało się podłączyć folderu. Szczegóły: {ACCESS / "mount.log"}')
    temporary = DATA / ('.videos-' + uuid4().hex)
    try:
        registry = DATA / 'metadata/recordings.json'
        records = json.loads(registry.read_text(encoding='utf-8')) if registry.exists() else {}
        for ident, row in records.items():
            original = Path(row['filepath'])
            original = original if original.is_absolute() else ROOT / original
            relative = original.relative_to(videos)
            source = MOUNT / relative
            if not source.is_file():
                raise FileNotFoundError(f'{ident}: brak {relative} w chmurze. Dotychczasowe ścieżki pozostają bez zmian.')
            size = (row.get('metadata') or {}).get('size_bytes')
            if size is not None and source.stat().st_size != size:
                raise ValueError(f'{ident}: rozmiar źródła w chmurze różni się od rejestru.')
        backup = ACCESS / 'previous_video_link.txt'
        if videos.is_symlink() and videos.resolve() != MOUNT and not backup.exists():
            with backup.open('x', encoding='utf-8') as stream:
                stream.write(str(videos.readlink()))
        temporary.symlink_to(MOUNT, target_is_directory=True)
        os.replace(temporary, videos)
    except Exception:
        subprocess.run(['diskutil', 'unmount', str(MOUNT)], check=True)
        raise
    finally:
        temporary.unlink(missing_ok=True)
    print('Połączono. ID i zapisane metadane pozostają bez zmian.\n'
          'Nowe filmy dodawaj do wideo_rozpoznawanie_swin w OneDrive.\n'
          'Projekt czyta filmy przez sieć; zdjęcia i adnotacje zapisuje lokalnie.')


if __name__ == '__main__':
    try:
        main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f'Polecenie rclone/systemu zakończyło się błędem {exc.returncode}. '
                         'Sprawdź komunikat powyżej i data/cloud_access/mount.log.') from None
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
