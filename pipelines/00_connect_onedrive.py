
"""Połącz filmy z OneDrive przez SharePoint API, tylko do odczytu.

Konfiguracja i odnowienie tokena: python pipelines/00_connect_onedrive.py configure
Połączenie: python pipelines/00_connect_onedrive.py
Odłączenie: python pipelines/00_connect_onedrive.py disconnect
"""
import argparse
import configparser
from getpass import getpass
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from urllib.parse import parse_qs, unquote, urlsplit
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
MOUNT = DATA / 'cloud_videos'
REMOTE = 'onedrive_pigs:wideo_rozpoznawanie_swin'
ACCESS = DATA / 'cloud_access'
REMOTE_NAME = REMOTE.split(':', 1)[0]


def configure(config_path):
    if not sys.stdin.isatty():
        raise ValueError('Konfigurację uruchom w interaktywnym terminalu PyCharm lub macOS.')
    if MOUNT.is_mount():
        raise ValueError('Najpierw odłącz filmy poleceniem: python pipelines/00_connect_onedrive.py disconnect')
    if config_path.is_symlink():
        raise ValueError('rclone.conf nie może być dowiązaniem symbolicznym.')

    print('W OneDrive w przeglądarce otwórz narzędzia deweloperskie → Network.')
    print('Wyszukaj driveAccessToken i skopiuj PARĘ pól z tej samej odpowiedzi:')
    print('  .driveUrl oraz .driveAccessToken')
    print('  albo .driveUrlV21 oraz .driveAccessTokenV21')
    print('Nie wysyłaj tokena do czatu, repozytorium ani plików projektu.', flush=True)

    drive_url = input('\nWklej pełną wartość .driveUrl: ').strip().strip('"')
    match = re.fullmatch(r'(https://[^?#]+)/(v2\.0|v2\.1)/drives/([^/?#]+)', drive_url.rstrip('/'))
    if not match:
        raise ValueError('Nieprawidłowy .driveUrl. Oczekiwano adresu zakończonego /v2.0/drives/ID lub /v2.1/drives/ID.')
    tenant_url, version, drive_id = match.groups()
    host = urlsplit(tenant_url).hostname or ''
    if not host.endswith(('.sharepoint.com', '.sharepoint.us', '.sharepoint.cn')) or not tenant_url.endswith('/_api'):
        raise ValueError('Adres musi pochodzić z oficjalnej domeny SharePoint i wskazywać endpoint /_api.')

    raw_token = getpass('Wklej odpowiadający .driveAccessToken (wpis ukryty): ').strip().strip('"')
    if raw_token.startswith('access_token='):
        token_values = parse_qs(raw_token).get('access_token', [])
        access_token = token_values[0] if token_values else ''
    else:
        access_token = unquote(raw_token)
    if not access_token or any(char.isspace() for char in access_token):
        raise ValueError('Nieprawidłowy token. Wklej tylko wartość .driveAccessToken z tej samej odpowiedzi co adres.')

    content = configparser.ConfigParser(interpolation=None)
    if config_path.is_file():
        config_path.chmod(0o600)
        with config_path.open(encoding='utf-8') as stream:
            content.read_file(stream)
    if content.has_section(REMOTE_NAME):
        content.remove_section(REMOTE_NAME)
    content.add_section(REMOTE_NAME)
    for key, value in {
        'type': 'onedrive',
        'token': json.dumps({
            'access_token': access_token,
            'token_type': 'Bearer',
            'refresh_token': '',
            'expiry': '2045-12-31T23:59:59Z',
        }, separators=(',', ':')),
        'drive_id': unquote(drive_id),
        'tenant_url': tenant_url,
        'tenant_api_version': version,
        'drive_type': 'business',
    }.items():
        content.set(REMOTE_NAME, key, value)

    output = io.StringIO()
    content.write(output)
    if config_path.exists():
        backup = config_path.with_name(f'rclone.conf.backup-{uuid4().hex}')
        descriptor = os.open(backup, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(config_path.read_bytes())
    temporary = config_path.with_name(f'.rclone.conf.{uuid4().hex}.tmp')
    try:
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
            stream.write(output.getvalue())
        os.replace(temporary, config_path)
    finally:
        temporary.unlink(missing_ok=True)

    print(f'Zapisano połączenie {REMOTE_NAME} ({version}). Token nie został wyświetlony.')
    print('Token nie odnawia się automatycznie. Gdy wygaśnie, ponownie uruchom configure.')
    print('Teraz uruchom: python pipelines/00_connect_onedrive.py')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', nargs='?', choices=('configure', 'connect', 'disconnect'), default='connect')
    action = parser.parse_args().action
    if action == 'disconnect':
        if MOUNT.is_mount():
            subprocess.run(['diskutil', 'unmount', str(MOUNT)], check=True)
        print('Odłączono filmy. Lokalne zdjęcia i metadane pozostają dostępne.')
        return

    ACCESS.mkdir(parents=True, exist_ok=True, mode=0o700)
    ACCESS.chmod(0o700)
    config = ACCESS / 'rclone.conf'
    if action == 'configure':
        configure(config)
        return

    binary = ROOT / '.tools/rclone'
    if not binary.is_file():
        installed = shutil.which('rclone')
        if not installed:
            raise FileNotFoundError('Zainstaluj oficjalne rclone dla macOS; instrukcja w README.md.')
        binary = Path(installed)
    if not config.is_file():
        raise FileNotFoundError('Najpierw uruchom: python pipelines/00_connect_onedrive.py configure')
    if config.is_symlink():
        raise ValueError('rclone.conf nie może być dowiązaniem symbolicznym.')

    configuration = configparser.ConfigParser(interpolation=None)
    with config.open(encoding='utf-8') as stream:
        configuration.read_file(stream)
    required = ('type', 'tenant_url', 'drive_id', 'drive_type', 'token')
    if not configuration.has_section(REMOTE_NAME) or any(
        not configuration.get(REMOTE_NAME, key, fallback='') for key in required
    ) or configuration.get(REMOTE_NAME, 'type') != 'onedrive':
        raise ValueError(f'Połączenie {REMOTE_NAME} nie jest skonfigurowane metodą SharePoint. Uruchom configure.')

    command = [str(binary), '--config', str(config)]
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
    except (OSError, ValueError, configparser.Error) as exc:
        raise SystemExit(str(exc)) from None
