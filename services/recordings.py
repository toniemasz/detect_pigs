"""Centralny rejestr; stare ID są aliasami, bez zmiany starych plików."""
import json
import copy
import math
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from configs import settings
from .errors import BatchOperationError
from .io import absolute, atomic_write, video_folder
from services.huggingface import auto_sync

VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}

TEXT_FIELDS = ('recording_date', 'farm', 'building', 'pen', 'camera',
               'camera_position', 'recording_type', 'description')
CUSTOM_FIELD_PREFIX = 'custom:'
TECH_FIELDS = ('frame_rate', 'total_frame_count', 'frame_width', 'frame_height',
               'duration', 'size_bytes')


def registry_path():
    return settings.DATA / 'metadata/recordings.json'


def custom_column_labels(records):
    return {
        field: field.removeprefix(CUSTOM_FIELD_PREFIX)
        for row in records.values()
        for field in row if field.startswith(CUSTOM_FIELD_PREFIX)
    }


def canonical_id(value):
    if not isinstance(value, str) or not re.fullmatch(r'(?:rec|REC)_[0-9]{4,}', value):
        raise ValueError(f'Niepoprawne ID nagrania: {value}')
    return value.lower()


def validate_registry(records):
    if not isinstance(records, dict):
        raise ValueError('Rejestr musi być słownikiem')
    aliases, paths, hashes = set(), set(), set()
    for ident, row in records.items():
        if canonical_id(ident) != ident or not isinstance(row, dict) or row.get('recording_id') != ident:
            raise ValueError(f'Niespójne ID: {ident}')
        alias = row.get('legacy_recording_id') or ident
        if canonical_id(alias) != ident or alias in aliases:
            raise ValueError(f'Konflikt aliasu: {alias}')
        aliases.add(alias)
        if row.get('dataset_split') not in (None, 'train', 'val', 'test'):
            raise ValueError(f'{ident}: dataset_split musi być train, val, test lub null')
        count = row.get('pig_count')
        if count is not None and (type(count) is not int or count < 0):
            raise ValueError(f'{ident}: pig_count musi być całkowite >= 0 lub null')
        for field in TEXT_FIELDS:
            if row.get(field) is not None and not isinstance(row[field], str):
                raise ValueError(f'{ident}: {field} musi być tekstem lub null')
        if row.get('recording_date') is not None:
            from datetime import date
            date.fromisoformat(row['recording_date'])
        for field, seen in (('filepath', paths), ('sha256', hashes)):
            value = row.get(field)
            if value is not None:
                if not isinstance(value, str) or not value.strip() or value in seen:
                    raise ValueError(f'{ident}: konflikt lub niepoprawne {field}')
                seen.add(value)
        meta = row.get('metadata')
        if meta is not None:
            if not isinstance(meta, dict):
                raise ValueError(f'{ident}: metadata musi być słownikiem lub null')
            for field in TECH_FIELDS:
                value = meta.get(field)
                if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value <= 0):
                    raise ValueError(f'{ident}: niepoprawne metadata.{field}')
    json.dumps(records, allow_nan=False)
    return records


def read_registry():
    path = registry_path()
    if not path.exists():
        if (settings.DATA / 'recordings.json').exists():
            raise ValueError('Najpierw wykonaj bezpieczną migrację starego rejestru')
        raise FileNotFoundError(f'Brak rejestru nagrań: {path}. Uruchom wykrywanie nagrań.')
    return validate_registry(json.loads(path.read_text(encoding='utf-8')))


def write_registry(records, *, expected=None):
    """Jeden writer; atomowy zapis z kopią poprzedniej wersji."""
    validate_registry(records)
    path = registry_path()
    if expected is not None:
        current = read_registry() if path.exists() or (settings.DATA / 'recordings.json').exists() else {}
        if current != expected:
            raise ValueError('Rejestr zmienił się od odczytu. Odśwież widok przed zapisem.')
    if path.exists():
        backup = settings.DATA / 'backups' / ('recordings_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '.json')
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, backup)
    atomic_write(path, json.dumps(records, ensure_ascii=False, indent=2, allow_nan=False) + '\n')

    auto_sync()


def pipeline_records(records):
    """Widok zgodności dla istniejących klatek REC_… i starszych skryptów."""
    result = {}
    for ident, row in records.items():
        copy = dict(row)
        alias = copy.pop('legacy_recording_id', None) or ident
        copy['recording_id'] = alias
        result[alias] = copy
    return result


def central_records(records):
    result = {}
    for alias, row in records.items():
        ident = canonical_id(alias)
        if ident in result:
            raise ValueError(f'Konflikt ID: {ident}')
        copy = dict(row, recording_id=ident)
        if alias != ident:
            copy['legacy_recording_id'] = alias
        result[ident] = copy
    return result


def frame_recording_id(frame_id, records):
    match = re.fullmatch(r'((?:rec|REC)_[0-9]{4,})_F[0-9]+', frame_id)
    if not match or canonical_id(match[1]) not in records:
        raise ValueError(f'Brak powiązania klatki: {frame_id}')
    ident = canonical_id(match[1])
    row = records[ident]
    if match[1] != (row.get('legacy_recording_id') or ident):
        raise ValueError(f'Klatka ma niezgodny alias: {frame_id}')
    return ident


def missing_fields(row):
    return [name for name in settings.REQUIRED_RECORDING_FIELDS
            if row.get(name) is None or (isinstance(row.get(name), str)
                and (not row[name].strip() or row[name].strip() == '-'))]


def source_signature(path):
    stat = Path(path).stat()
    return {'size_bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}


def probe_video(path):
    import cv2
    path = absolute(path)
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f'Nie można otworzyć filmu: {path}')
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        width, height = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if any(not math.isfinite(v) or v <= 0 for v in (fps, count, width, height)):
            raise ValueError(f'Niepoprawny nagłówek filmu: {path}')
        return {'frame_rate': fps, 'total_frame_count': int(count),
                'frame_width': int(width), 'frame_height': int(height),
                'duration': count / fps, 'size_bytes': path.stat().st_size}
    finally:
        cap.release()


def file_identity(path):
    logical = Path(path).expanduser()
    logical = logical if logical.is_absolute() else settings.ROOT / logical
    folder = settings.DATA / 'videos'
    if logical.is_relative_to(folder) and folder.is_symlink() and folder.resolve() == settings.CLOUD_VIDEOS:
        return str(logical).casefold()
    path = absolute(path)
    if path.exists():
        stat = path.stat()
        return (stat.st_dev, stat.st_ino)
    return str(path.resolve())


def discover_recordings():
    """Wykryj pliki po nazwie i atrybutach, bez otwierania nagrań."""
    records = read_registry() if registry_path().exists() or (settings.DATA / 'recordings.json').exists() else {}
    updated = copy.deepcopy(records)
    text_fields = (*TEXT_FIELDS, *custom_column_labels(records))
    folder = video_folder()
    known_paths = {str(absolute(r['filepath'])).casefold() for r in records.values() if r.get('filepath')}
    known = {file_identity(r['filepath']) for r in records.values() if r.get('filepath')}
    added, errors = [], []
    if not folder.is_dir():
        raise FileNotFoundError(f'Folder filmów jest niedostępny: {folder}')
    for path in sorted(folder.rglob('*')):
        if path.suffix.lower() not in VIDEO_SUFFIXES or not path.is_file():
            continue
        resolved = str(path.resolve()).casefold()
        if resolved in known_paths:
            continue
        identity = file_identity(path)
        if identity in known:
            continue
        try:
            signature = source_signature(path)
        except OSError as exc:
            errors.append(f'{path.name}: nie można odczytać atrybutów pliku ({exc})')
            continue
        number = max((int(k.split('_')[1]) for k in updated), default=0) + 1
        ident = f'rec_{number:04d}'
        updated[ident] = {**dict.fromkeys(text_fields), 'recording_id': ident,
                          'filepath': str(path.absolute()), 'pig_count': None,
                          'sha256': None, 'metadata': {'size_bytes': signature['size_bytes']},
                          'source_signature': signature,
                          'extraction_roi': None, 'extraction_polygon': None,
                          'metadata_source': 'filesystem attributes only; video header not read'}
        known.add(identity)
        known_paths.add(resolved)
        added.append(ident)
    if added or not registry_path().exists():
        write_registry(updated, expected=records)
    missing_sources = [k for k, r in updated.items()
                       if not r.get('filepath') or not absolute(r['filepath']).is_file()]
    report = {'added': added, 'errors': errors, 'missing_sources': missing_sources}
    if errors or missing_sources:
        raise BatchOperationError('Wykrywanie nagrań zakończone z błędami; zobacz raport.', report)
    return report


def update_metadata(ident, values, pig_count, *, expected):
    ident = canonical_id(ident)
    if ident not in expected:
        raise ValueError(f'Nieznane nagranie: {ident}')
    if set(values) - set(TEXT_FIELDS) - custom_column_labels(expected).keys():
        raise ValueError('Do edycji podaj wyłącznie pola opisowe nagrania.')
    text = pig_count.strip()
    if text and (not text.isascii() or not text.isdigit()):
        raise ValueError('Liczba świń musi być całkowita >= 0 lub pusta.')
    updated = copy.deepcopy(expected)
    updated[ident].update({field: value.strip() or None for field, value in values.items()})
    updated[ident]['pig_count'] = int(text) if text else None
    write_registry(updated, expected=expected)
    return updated


def load_recordings():
    """Jawny widok historycznych aliasów tego samego centralnego rejestru."""
    return pipeline_records(read_registry())


def save_recordings(records):
    return write_registry(central_records(records))
