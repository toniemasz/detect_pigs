"""Lokalna rejestracja i ekstrakcja; jeden proces zapisujący naraz."""
import copy
import hashlib
import json
import math
import os
from uuid import uuid4
from datetime import datetime, timezone
from pathlib import Path
from configs import settings
from .common import absolute, atomic_write, digest
from .metadata import (canonical_id, read_registry, write_registry, missing_fields,
                       TEXT_FIELDS)

VIDEO_SUFFIXES = {'.mp4', '.mov', '.avi', '.mkv', '.m4v', '.webm'}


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


def _file_identity(path):
    path = Path(path)
    if path.exists():
        stat = path.stat()
        return (stat.st_dev, stat.st_ino)
    return str(path.resolve())


def discover_recordings():
    """Odczytaj nagłówki nowych plików w data/videos; nie zgaduj danych ręcznych."""
    records = read_registry()
    updated = copy.deepcopy(records)
    known = {_file_identity(r['filepath']) for r in records.values() if r.get('filepath')}
    added, errors = [], []
    folder = settings.DATA / 'videos'
    folder.mkdir(parents=True, exist_ok=True)
    for path in sorted(folder.rglob('*')):
        if not path.is_file() or path.suffix.lower() not in VIDEO_SUFFIXES:
            continue
        identity = _file_identity(path)
        if identity in known:
            continue
        try:
            metadata = probe_video(path)
        except (OSError, ValueError) as exc:
            errors.append(str(exc))
            continue
        number = max((int(k.split('_')[1]) for k in updated), default=0) + 1
        ident = f'rec_{number:04d}'
        updated[ident] = {**dict.fromkeys(TEXT_FIELDS), 'recording_id': ident,
                          'filepath': str(path.resolve()), 'pig_count': None,
                          'sha256': None, 'metadata': metadata,
                          'source_signature': source_signature(path),
                          'extraction_roi': None, 'extraction_polygon': None,
                          'metadata_source': 'local video header; manual fields unknown'}
        known.add(identity)
        added.append(ident)
    if added:
        write_registry(updated, expected=records)
    missing_sources = [k for k, r in updated.items()
                       if not r.get('filepath') or not Path(r['filepath']).is_file()]
    return {'added': added, 'errors': errors, 'missing_sources': missing_sources}


def pending_recordings():
    return [ident for ident in read_registry()
            if not (settings.DATA / 'frames' / ident / 'extraction.json').exists()
            or not read_extraction(ident)['complete']]


def extraction_folder(recording_id):
    return settings.DATA / 'frames' / canonical_id(recording_id)


def read_extraction(recording_id):
    return json.loads((extraction_folder(recording_id) / 'extraction.json').read_text(encoding='utf-8'))


def _json_text(value):
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'


def _write_new(path, content):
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


def verify_extraction(recording_id, *, require_complete=True):
    ident = canonical_id(recording_id)
    folder = extraction_folder(ident)
    plan = read_extraction(ident)
    if plan.get('recording_id') != ident or (require_complete and not plan.get('complete')):
        raise ValueError(f'{ident}: ekstrakcja nieukończona lub niespójna')
    result = []
    for frame_id in plan['frames']:
        if not frame_id.startswith(ident + '_F') or '/' in frame_id or '\\' in frame_id:
            raise ValueError('Nieprawidłowe ID klatki w manifeście')
        sidecar = folder / (frame_id + '.json')
        row = json.loads(sidecar.read_text(encoding='utf-8'))
        image = folder / (frame_id + '.jpg')
        if (row['frame_id'] != frame_id or row['recording_id'] != ident
                or row['filename'] != image.name
                or frame_id != f"{ident}_F{row['frame_number']:08d}"
                or row['pig_count'] != plan['recording_snapshot'].get('pig_count')
                or row['recording_metadata'] != plan['recording_snapshot']
                or row['source_signature'] != plan['source_signature']
                or row['extraction'] != plan['config']
                or digest(image) != row['image_sha256']):
            raise ValueError(f'Uszkodzone powiązanie lub JPG: {frame_id}')
        result.append((image, sidecar, row))
    if len(set(plan['frames'])) != len(plan['frames']):
        raise ValueError('Powtórzone ID klatki')
    return plan, result


def extract_frames(recording_id, interval_seconds=3, *, allow_missing=False, use_saved_roi=False,
                   overwrite=False, select_roi=False):
    """Numery od zera. Osobny JPG+JSON i dziennik umożliwiający bezpieczne wznowienie."""
    import cv2
    ident = canonical_id(recording_id)
    if overwrite and (extraction_folder(ident) / 'labels').exists():
        raise ValueError('Ekstrakcja zawiera zaimportowane etykiety. Nadpisanie zablokowane; najpierw zabezpiecz i świadomie zweryfikuj anotacje.')
    if type(interval_seconds) not in (int, float) or not math.isfinite(interval_seconds) or interval_seconds <= 0:
        raise ValueError('Interwał musi być dodatni i skończony')
    records = read_registry()
    if ident not in records:
        raise ValueError(f'Nieznane nagranie: {ident}')
    recording = records[ident]
    missing = missing_fields(recording)
    if missing and not allow_missing:
        raise ValueError(f'{ident}: uzupełnij metadane: {", ".join(missing)}')
    source = absolute(recording['filepath'])
    signature = source_signature(source)
    if recording.get('source_signature') and recording['source_signature'] != signature:
        raise ValueError('Film zmienił się od rejestracji; sprawdź źródło, nie nadpisuj rejestru')
    actual = probe_video(source)
    for key, value in actual.items():
        stored = (recording.get('metadata') or {}).get(key)
        if stored is not None and not math.isclose(stored, value, rel_tol=1e-6):
            raise ValueError(f'Parametry źródła różnią się od rejestru: {key}')
    roi = recording.get('extraction_roi') if use_saved_roi else None
    polygon = recording.get('extraction_polygon') if use_saved_roi else None
    if select_roi:
        if not overwrite and (extraction_folder(ident) / 'extraction.json').exists():
            previous = read_extraction(ident)
            roi, polygon = previous['config']['roi'], previous['config']['polygon']
        else:
            from .roi import select_video_roi, _polygon_bounds
            selection = select_video_roi(source, ident)
            polygon = selection.get('polygon') if isinstance(selection, dict) else None
            roi = (_polygon_bounds(polygon, actual['frame_width'], actual['frame_height'])
                   if polygon is not None else selection)
    if use_saved_roi and not select_roi and roi is None:
        raise ValueError('Brak zapisanego ROI; wyłącz użycie ROI, aby zapisać cały kadr')
    if roi is not None:
        if (len(roi) != 4 or any(type(n) is not int for n in roi)
                or min(roi[:2]) < 0 or min(roi[2:]) <= 0
                or roi[0] + roi[2] > actual['frame_width'] or roi[1] + roi[3] > actual['frame_height']):
            raise ValueError('Niepoprawne zapisane ROI')
    if select_roi and (recording.get('extraction_roi') != roi
                       or recording.get('extraction_polygon') != polygon):
        updated = copy.deepcopy(records)
        updated[ident]['extraction_roi'] = roi
        updated[ident]['extraction_polygon'] = polygon
        write_registry(updated, expected=records)
        recording = updated[ident]
    config = {'interval_seconds': float(interval_seconds), 'jpeg_quality': 95,
              'roi': roi, 'polygon': polygon}
    folder = extraction_folder(ident)
    if overwrite and folder.exists():
        import shutil
        shutil.rmtree(folder)
    folder.mkdir(parents=True, exist_ok=True)
    plan_path = folder / 'extraction.json'
    snapshot = copy.deepcopy(recording)
    if plan_path.exists():
        plan, _ = verify_extraction(ident, require_complete=False)
        if (plan['config'] != config or plan['source_signature'] != signature
                or plan['recording_snapshot'] != snapshot):
            raise ValueError('Zmieniono parametry, źródło lub metadane istniejącej ekstrakcji. Zachowaj jej snapshot; nie nadpisuj plików.')
        if plan['complete']:
            return {'recording_id': ident, 'frames': len(plan['frames']), 'already_complete': True}
    else:
        if any(folder.iterdir()):
            raise ValueError('Folder zawiera pliki bez manifestu; wymagana ręczna weryfikacja')
        plan = {'schema_version': 1, 'recording_id': ident, 'source_signature': signature,
                'recording_snapshot': snapshot, 'source_metadata': actual, 'config': config,
                'created_at': datetime.now(timezone.utc).isoformat(), 'complete': False, 'frames': []}
        atomic_write(plan_path, _json_text(plan))
    cap = cv2.VideoCapture(str(source))
    try:
        if not cap.isOpened():
            raise ValueError('Nie można otworzyć filmu')
        tick, target = 0, 0
        for index in range(actual['total_frame_count']):
            if not cap.grab():
                raise ValueError(f'Przerwana ekstrakcja: błąd odczytu klatki {index}')
            if index != target:
                continue
            frame_id = f'{ident}_F{index:08d}'
            if frame_id not in plan['frames']:
                ok, image = cap.retrieve()
                if not ok:
                    raise ValueError(f'Nie można zdekodować klatki {index}')
                if polygon is not None:
                    import numpy as np
                    points = np.asarray(polygon)
                    if (points.ndim != 2 or points.shape[0] < 3 or points.shape[1] != 2
                            or not np.issubdtype(points.dtype, np.integer)
                            or (points < 0).any() or (points[:, 0] >= image.shape[1]).any()
                            or (points[:, 1] >= image.shape[0]).any()):
                        raise ValueError('Niepoprawny zapisany wielokąt')
                    mask = np.zeros(image.shape[:2], dtype=np.uint8)
                    cv2.fillPoly(mask, [points.astype(np.int32)], 255)
                    image = cv2.bitwise_and(image, image, mask=mask)
                if roi is not None:
                    x, y, width, height = roi
                    image = image[y:y+height, x:x+width]
                ok, encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, config['jpeg_quality']])
                if not ok:
                    raise ValueError(f'Nie można zakodować JPG: {frame_id}')
                content = encoded.tobytes()
                row = {'schema_version': 1, 'frame_id': frame_id, 'recording_id': ident,
                       'filename': frame_id + '.jpg', 'frame_number': index, 'frame_number_base': 0,
                       'timestamp_seconds': index / actual['frame_rate'],
                       'timestamp_basis': 'frame_number / nominal_fps; approximate for variable frame rate',
                       'width': image.shape[1], 'height': image.shape[0],
                       'image_sha256': hashlib.sha256(content).hexdigest(),
                       'pig_count': snapshot.get('pig_count'), 'pig_count_source': 'recording metadata; not visible detections',
                       'visible_pig_count': None, 'recording_metadata': snapshot,
                       'source_signature': signature, 'extraction': config}
                # JSON powstaje pierwszy; osierocony JPG nigdy nie dostaje zgadywanych metadanych.
                _write_new(folder / (frame_id + '.json'), _json_text(row).encode('utf-8'))
                _write_new(folder / (frame_id + '.jpg'), content)
                plan['frames'].append(frame_id)
                atomic_write(plan_path, _json_text(plan))
            tick += 1
            target = max(index + 1, round(tick * interval_seconds * actual['frame_rate']))
    finally:
        cap.release()
    if source_signature(source) != signature:
        raise ValueError('Źródło zmieniło się podczas ekstrakcji')
    plan['complete'] = True
    atomic_write(plan_path, _json_text(plan))
    verify_extraction(ident)
    return {'recording_id': ident, 'frames': len(plan['frames']), 'already_complete': False}


def get_frame_metadata(frame_id):
    import re
    match = re.fullmatch(r'(rec_[0-9]{4,})_F[0-9]{8,}', frame_id)
    if not match:
        raise ValueError('Niepoprawne ID lokalnej klatki')
    row = json.loads((extraction_folder(match[1]) / (frame_id + '.json')).read_text(encoding='utf-8'))
    return {'frame': row, 'recording': read_registry().get(match[1]),
            'recording_snapshot': row['recording_metadata']}
