"""Ekstrakcja, wznowienie i odtworzenie klatek jako jawne operacje."""
import copy
from contextlib import contextmanager
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
from datetime import datetime, timezone
from configs import settings
from .io import absolute, atomic_write, digest, write_new
from .recordings import canonical_id, read_registry, write_registry, missing_fields, source_signature, probe_video
from services.huggingface import auto_sync

def pending_recordings():
    return [ident for ident in read_registry()
            if not (settings.DATA / 'frames' / ident / 'extraction.json').exists()
            or not read_extraction(ident)['complete']]

def extraction_folder(recording_id):
    return settings.DATA / 'frames' / canonical_id(recording_id)

def read_extraction(recording_id):
    return json.loads((extraction_folder(recording_id) / 'extraction.json').read_text(encoding='utf-8'))


@contextmanager
def downloaded_source(recording_id, progress=None, waiting=None):
    """Pobierz cały film przed otwarciem; usuń kopię również po błędzie."""
    recording = read_registry()[canonical_id(recording_id)]
    source = absolute(recording['filepath'])
    signature = source_signature(source)
    size = signature['size_bytes']
    if size <= 0:
        raise ValueError('Nagranie jest puste.')
    with TemporaryDirectory(prefix='detect_pigs_') as temporary:
        target = Path(temporary) / source.name
        if shutil.disk_usage(temporary).free < size:
            raise OSError('Za mało miejsca na tymczasową kopię nagrania.')
        copied = 0
        checksum = hashlib.sha256()
        last_progress = time.monotonic()
        last_data = time.monotonic()
        if progress:
            progress(0, size)
        with target.open('xb') as outgoing:
            while copied < size:
                try:
                    # Odczyt wywołuje pobranie tylko bieżącego pliku; po chwilowym
                    # błędzie wracamy do niego, zamiast otwierać kolejne nagranie.
                    with source.open('rb') as incoming:
                        incoming.seek(copied)
                        while chunk := incoming.read(8 * 1024 * 1024):
                            outgoing.write(chunk)
                            copied += len(chunk)
                            checksum.update(chunk)
                            last_data = time.monotonic()
                            if copied > size:
                                raise ValueError('Rozmiar źródła zmienił się podczas pobierania.')
                            if progress and last_data - last_progress >= 0.25:
                                progress(copied, size)
                                last_progress = last_data
                    if copied != size:
                        raise ValueError('Odczyt zakończył się przed pobraniem całego nagrania.')
                except OSError as exc:
                    if exc.errno not in {errno.EAGAIN, errno.EBUSY, errno.EDEADLK, errno.ETIMEDOUT}:
                        raise
                    elapsed = time.monotonic() - last_data
                    if elapsed >= 30 * 60:
                        raise TimeoutError(
                            f'{source.name}: brak postępu pobierania przez 30 minut. '
                            f'Ostatni błąd: {exc}'
                        ) from exc
                    if waiting:
                        waiting(f'{source.name}: oczekiwanie na dostępność pliku w chmurze '
                                f'({int(elapsed)} s bez nowych danych). Ponawiam odczyt tego samego '
                                f'nagrania. Ostatni błąd: {exc}')
                    time.sleep(2)
        if copied != size or source_signature(source) != signature:
            raise ValueError('Nie pobrano całego nagrania lub źródło zmieniło się podczas pobierania.')
        os.utime(target, ns=(signature['mtime_ns'], signature['mtime_ns']))
        if recording.get('sha256') and checksum.hexdigest() != recording['sha256']:
            raise ValueError('Pobrane nagranie ma inną sumę SHA-256 niż zapisane źródło.')
        if progress:
            progress(size, size)
        yield target


def _json_text(value):
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'

def verify_extraction(recording_id, *, require_complete=True, verify_images=True):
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
                or not image.is_file()
                or (verify_images and digest(image) != row['image_sha256'])):
            raise ValueError(f'Uszkodzone powiązanie lub JPG: {frame_id}')
        result.append((image, sidecar, row))
    if len(set(plan['frames'])) != len(plan['frames']):
        raise ValueError('Powtórzone ID klatki')
    return plan, result

def _prepare(recording_id, interval_seconds, roi, polygon, allow_missing, source_path=None):
    ident = canonical_id(recording_id)
    if type(interval_seconds) not in (int, float) or not math.isfinite(interval_seconds) or interval_seconds <= 0:
        raise ValueError('Interwał musi być dodatni i skończony')
    records = read_registry()
    if ident not in records:
        raise ValueError(f'Nieznane nagranie: {ident}')
    recording = records[ident]
    missing = missing_fields(recording)
    if missing and not allow_missing:
        raise ValueError(f'{ident}: uzupełnij metadane: {", ".join(missing)}')
    original_source = absolute(recording['filepath'])
    source = Path(source_path) if source_path is not None else original_source
    read_signature = source_signature(original_source)
    if source_signature(source) != read_signature:
        raise ValueError('Kopia lokalna nie odpowiada aktualnemu źródłu. Pobierz nagranie ponownie.')
    signature = read_signature
    expected = recording.get('source_signature')
    if expected is None and (extraction_folder(ident) / 'extraction.json').exists():
        expected = read_extraction(ident)['source_signature']
    if expected and expected != read_signature:
        if expected['size_bytes'] != read_signature['size_bytes'] or not recording.get('sha256'):
            raise ValueError('Film zmienił się od rejestracji; brak potwierdzenia identycznej zawartości.')
        print(f'{ident}: zmieniony czas pliku. Weryfikacja SHA-256 całego filmu przez odczyt strumieniowy…', flush=True)
        if digest(source) != recording['sha256'] or source_signature(source) != read_signature:
            raise ValueError('Zawartość filmu różni się od zarejestrowanego źródła.')
        signature = expected
    elif expected is None and original_source.is_relative_to(settings.CLOUD_VIDEOS) and recording.get('sha256'):
        print(f'{ident}: weryfikacja SHA-256 źródła w chmurze…', flush=True)
        if digest(source) != recording['sha256'] or source_signature(source) != read_signature:
            raise ValueError('Zawartość filmu różni się od zarejestrowanego źródła.')
    actual = probe_video(source)
    for key, value in actual.items():
        stored = (recording.get('metadata') or {}).get(key)
        if stored is not None and not math.isclose(stored, value, rel_tol=1e-6):
            raise ValueError(f'Parametry źródła różnią się od rejestru: {key}')
    if polygon is not None:
        polygon = [list(point) for point in polygon]
        bounds = polygon_bounds(polygon, actual['frame_width'], actual['frame_height'])
        if roi is not None and list(roi) != list(bounds):
            raise ValueError('ROI nie odpowiada granicom wielokąta.')
        roi = bounds
    if roi is not None:
        roi = list(roi)
        if (len(roi) != 4 or any(type(n) is not int for n in roi)
                or min(roi[:2]) < 0 or min(roi[2:]) <= 0
                or roi[0] + roi[2] > actual['frame_width'] or roi[1] + roi[3] > actual['frame_height']):
            raise ValueError('Niepoprawne zapisane ROI')
    config = {'interval_seconds': float(interval_seconds), 'jpeg_quality': 95,
              'roi': roi, 'polygon': polygon}
    return {'ident': ident, 'records': records, 'recording': recording, 'source': source,
            'original_source': original_source, 'signature': signature,
            'read_signature': read_signature, 'actual': actual, 'config': config}


def extract_frames(recording_id, interval_seconds=3, *, roi=None, polygon=None, allow_missing=False,
                   progress=None, source_path=None):
    folder = extraction_folder(recording_id)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f'{folder}: wybierz jawnie wznowienie albo odtworzenie ekstrakcji.')
    context = _prepare(recording_id, interval_seconds, roi, polygon, allow_missing, source_path)
    return _extract(context, progress)


def resume_extraction(recording_id, *, allow_missing=False, progress=None):
    plan = read_extraction(recording_id)
    config = plan['config']
    context = _prepare(recording_id, config['interval_seconds'], config['roi'], config['polygon'], allow_missing)
    return _extract(context, progress)


def rebuild_extraction(recording_id, interval_seconds=3, *, roi=None, polygon=None, allow_missing=False, progress=None):
    ident = canonical_id(recording_id)
    folder = extraction_folder(ident)
    if (folder / 'labels').exists():
        raise ValueError('Ekstrakcja zawiera etykiety. Najpierw zabezpiecz i świadomie zweryfikuj anotacje.')
    context = _prepare(ident, interval_seconds, roi, polygon, allow_missing)
    if folder.exists():
        import shutil
        shutil.rmtree(folder)
    return _extract(context, progress)


def _extract(context, progress=None):
    """progress(odczytane_klatki, wszystkie_klatki, zapisane_zdjęcia)."""
    import cv2
    ident, records, recording = context['ident'], context['records'], context['recording']
    source, signature, actual = context['source'], context['signature'], context['actual']
    config = context['config']
    roi, polygon = config['roi'], config['polygon']
    mask = None
    if polygon is not None:
        import numpy as np
        mask = np.zeros((actual['frame_height'], actual['frame_width']), dtype=np.uint8)
        cv2.fillPoly(mask, [np.array(polygon, dtype=np.int32)], 255)
    interval_seconds = config['interval_seconds']
    folder = extraction_folder(ident)
    folder.mkdir(parents=True, exist_ok=True)
    plan_path = folder / 'extraction.json'
    snapshot = copy.deepcopy(recording)
    if plan_path.exists():
        plan, _ = verify_extraction(ident, require_complete=False)
        if (plan['config'] != config or plan['source_signature'] != signature
                or plan['recording_snapshot'] != snapshot):
            raise ValueError('Zmieniono parametry, źródło lub metadane istniejącej ekstrakcji. Zachowaj jej snapshot; nie nadpisuj plików.')
        if plan['complete']:
            if progress:
                progress(actual['total_frame_count'], actual['total_frame_count'], len(plan['frames']))
            return {'recording_id': ident, 'frames': len(plan['frames']), 'already_complete': True}
    else:
        if any(folder.iterdir()):
            raise ValueError('Folder zawiera pliki bez manifestu; wymagana ręczna weryfikacja')
        if recording.get('extraction_roi') != roi or recording.get('extraction_polygon') != polygon:
            updated = copy.deepcopy(records)
            updated[ident].update(extraction_roi=roi, extraction_polygon=polygon)
            write_registry(updated, expected=records)
            recording = updated[ident]
            snapshot = copy.deepcopy(recording)
        plan = {'schema_version': 1, 'recording_id': ident, 'source_signature': signature,
                'recording_snapshot': snapshot, 'source_metadata': actual, 'config': config,
                'created_at': datetime.now(timezone.utc).isoformat(), 'complete': False, 'frames': []}
        atomic_write(plan_path, _json_text(plan))
    cap = cv2.VideoCapture(str(source))
    last_progress = time.monotonic()
    try:
        if not cap.isOpened():
            raise ValueError('Nie można otworzyć filmu')
        tick, target = 0, 0
        if progress:
            progress(0, actual['total_frame_count'], len(plan['frames']))
        for index in range(actual['total_frame_count']):
            if not cap.grab():
                raise ValueError(f'Przerwana ekstrakcja: błąd odczytu klatki {index}')
            if progress and time.monotonic() - last_progress >= 0.25:
                progress(index + 1, actual['total_frame_count'], len(plan['frames']))
                last_progress = time.monotonic()
            if index != target:
                continue
            frame_id = f'{ident}_F{index:08d}'
            if frame_id not in plan['frames']:
                ok, image = cap.retrieve()
                if not ok:
                    raise ValueError(f'Nie można zdekodować klatki {index}')
                if image.shape[:2] != (actual['frame_height'], actual['frame_width']):
                    raise ValueError(f'{frame_id}: wymiary klatki różnią się od nagłówka filmu.')
                if mask is not None:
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
                write_new(folder / (frame_id + '.json'), _json_text(row).encode('utf-8'))
                write_new(folder / (frame_id + '.jpg'), content)
                plan['frames'].append(frame_id)
                atomic_write(plan_path, _json_text(plan))
            tick += 1
            target = max(index + 1, round(tick * interval_seconds * actual['frame_rate']))
    finally:
        cap.release()
    if (source_signature(source) != context['read_signature']
            or source_signature(context['original_source']) != context['read_signature']):
        raise ValueError('Źródło zmieniło się podczas ekstrakcji')
    plan['complete'] = True
    atomic_write(plan_path, _json_text(plan))
    if progress:
        print('\nSprawdzanie zapisanych zdjęć i metadanych…', flush=True)
    verify_extraction(ident)
    if progress:
        progress(actual['total_frame_count'], actual['total_frame_count'], len(plan['frames']))
    auto_sync()
    return {'recording_id': ident, 'frames': len(plan['frames']), 'already_complete': False}

def get_frame_metadata(frame_id):
    import re
    match = re.fullmatch(r'(rec_[0-9]{4,})_F[0-9]{8,}', frame_id)
    if not match:
        raise ValueError('Niepoprawne ID lokalnej klatki')
    row = json.loads((extraction_folder(match[1]) / (frame_id + '.json')).read_text(encoding='utf-8'))
    return {'frame': row, 'recording': read_registry().get(match[1]),
            'recording_snapshot': row['recording_metadata']}


def polygon_bounds(points, width, height):
    """Prosty wielokąt bez przecięć; prostokąt obejmujący wszystkie jego piksele."""
    import cv2
    import numpy as np

    if len(points) < 3 or any(len(p) != 2 for p in points):
        raise ValueError("Zaznacz co najmniej 3 różne narożniki")
    if any(type(v) is not int for p in points for v in p):
        raise ValueError("Wierzchołki muszą być całkowitymi współrzędnymi pikseli")
    if len({tuple(p) for p in points}) != len(points):
        raise ValueError("Narożniki nie mogą się powtarzać")
    if any(not (0 <= x < width and 0 <= y < height) for x, y in points):
        raise ValueError("Wielokąt poza obrazem")

    def orientation(a, b, c):
        return (b[0]-a[0]) * (c[1]-a[1]) - (b[1]-a[1]) * (c[0]-a[0])

    def on_segment(a, b, c):
        return min(a[0], b[0]) <= c[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= c[1] <= max(a[1], b[1])

    n = len(points)
    for i in range(n):
        a, b = points[i], points[(i+1) % n]
        for j in range(i+1, n):
            if j == i+1 or (i == 0 and j == n-1):
                continue
            c, d = points[j], points[(j+1) % n]
            o1, o2 = orientation(a, b, c), orientation(a, b, d)
            o3, o4 = orientation(c, d, a), orientation(c, d, b)
            if (o1 * o2 < 0 and o3 * o4 < 0) or any((
                o1 == 0 and on_segment(a, b, c), o2 == 0 and on_segment(a, b, d),
                o3 == 0 and on_segment(c, d, a), o4 == 0 and on_segment(c, d, b))):
                raise ValueError("Krawędzie nie mogą się przecinać; klikaj narożniki po obwodzie")
    vertices = np.array(points, dtype=np.int32)
    if cv2.contourArea(vertices) < 1:
        raise ValueError("Wielokąt musi mieć niezerową powierzchnię")
    return list(cv2.boundingRect(vertices))

