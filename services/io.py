"""Bezpieczny zapis plików, ścieżki i sumy kontrolne."""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
from uuid import uuid4
from configs import settings

def absolute(path):
    path = Path(path).expanduser()
    path = path if path.is_absolute() else settings.ROOT / path
    if path.is_relative_to(settings.DATA / 'videos'):
        video_folder()
    return path.resolve()

def video_folder():
    """Nie traktuj odłączonego dysku chmurowego jak pustego folderu lokalnego."""
    folder = settings.DATA / 'videos'
    if folder.is_symlink() and folder.resolve() == settings.CLOUD_VIDEOS:
        if not settings.CLOUD_VIDEOS.is_mount():
            raise FileNotFoundError('Filmy w chmurze są odłączone. Przywróć dostęp do źródeł wskazanych przez data/videos.')
    if folder.is_symlink() and not folder.is_dir():
        raise FileNotFoundError(f'Folder filmów jest niedostępny: {folder.resolve()}')
    return folder

def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def atomic_write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)

def write_new(path, content):
    """Nie nadpisuj istniejącego pliku; po przerwaniu sprawdź identyczność."""
    path = Path(path)
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f'Konflikt istniejącego pliku: {path}')
        return
    temporary = path.with_name('.' + path.name + '.' + uuid4().hex + '.tmp')
    try:
        with temporary.open('xb') as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)  # atomowe utworzenie bez nadpisania
        except FileExistsError:
            if path.read_bytes() != content:
                raise ValueError(f'Konflikt istniejącego pliku: {path}')
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def training_lock(run):
    """Jeden proces zapisujący wagi konkretnego eksperymentu."""
    lock = run / '.training.lock'
    try:
        stream = lock.open('x', encoding='utf-8')
    except FileExistsError as exc:
        raise RuntimeError(f'{lock}: sprawdź, czy inny proces nadal trenuje.') from exc
    try:
        with stream:
            stream.write(str(os.getpid()))
        yield
    finally:
        lock.unlink()
