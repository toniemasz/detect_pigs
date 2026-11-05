"""Centralny rejestr; stare ID są aliasami, bez zmiany starych plików."""
import json
import math
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from configs import settings

TEXT_FIELDS = ('recording_date', 'farm', 'building', 'pen', 'camera',
               'camera_position', 'recording_type', 'description')
TECH_FIELDS = ('frame_rate', 'total_frame_count', 'frame_width', 'frame_height',
               'duration', 'size_bytes')


def registry_path():
    return settings.DATA / 'metadata/recordings.json'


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
        return {}
    return validate_registry(json.loads(path.read_text(encoding='utf-8')))


def write_registry(records, *, expected=None):
    """Jeden writer; atomowy zapis z kopią poprzedniej wersji."""
    from .common import atomic_write
    validate_registry(records)
    path = registry_path()
    if expected is not None and read_registry() != expected:
        raise ValueError('Rejestr zmienił się od odczytu. Odśwież widok przed zapisem.')
    if path.exists():
        backup = settings.DATA / 'backups' / ('recordings_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '.json')
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, backup)
    atomic_write(path, json.dumps(records, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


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


def validate_split(split, records):
    """Wszystkie przydziały ręczne, na poziomie całego nagrania."""
    if not isinstance(split, dict) or set(split) != {'train', 'val', 'test'}:
        raise ValueError('Podział musi zawierać dokładnie train, val, test')
    seen = set()
    for part, ids in split.items():
        if not isinstance(ids, list):
            raise ValueError(f'{part}: wymagana lista ID')
        for ident in ids:
            if not isinstance(ident, str) or ident not in records:
                raise ValueError(f'Nieznane ID nagrania: {ident}')
            if ident in seen:
                raise ValueError(f'Nagranie występuje kilka razy w podziałach: {ident}')
            seen.add(ident)
    # Dwa rekordy tego samego źródła również nie mogą rozdzielić klatek.
    validate_registry(records)
    return split


def read_split(path, records):
    return validate_split(json.loads(Path(path).read_text(encoding='utf-8')), records)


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
