"""Kilka współdzielonych operacji; operacje plikowe, bez usług zewnętrznych."""
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4

from configs import settings


def absolute(path):
    path = Path(path).expanduser()
    return (path if path.is_absolute() else settings.ROOT / path).resolve()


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


def load_recordings():
    """Widok zgodności rejestru centralnego dla istniejących ID klatek."""
    from .metadata import read_registry, pipeline_records
    return pipeline_records(read_registry())


def save_recordings(records):
    from .metadata import central_records, write_registry
    write_registry(central_records(records))


