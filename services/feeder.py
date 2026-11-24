"""Adnotacje strefy pobierania pokarmu i eksport detekcji."""
import csv
import hashlib
import json
import math
from contextlib import contextmanager

from configs import settings


def saved_feeders(saved, pigs, target):
    if not saved.startswith(pigs):
        raise ValueError(f'{target}: zapis nie odpowiada bieżącym etykietom świń.')
    boxes = []
    for line in saved[len(pigs):].splitlines():
        fields = line.split()
        if len(fields) != 5 or fields[0] != b'1':
            raise ValueError(f'{target}: nieprawidłowa etykieta Feeder.')
        cx, cy, w, h = map(float, fields[1:])
        rect = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
        if w <= 0 or h <= 0 or not all(math.isfinite(v) and -1e-8 <= v <= 1 + 1e-8 for v in rect):
            raise ValueError(f'{target}: nieprawidłowe współrzędne paśnika.')
        boxes.append([min(1, max(0, v)) for v in rect])
    if len(boxes) > 2:
        raise ValueError(f'{target}: więcej niż dwa paśniki.')
    return boxes


def export_feeder_labels(samples, recording, destination):
    """Eksportuj tylko zapisane klatki zgodne z zatwierdzoną adnotacją świń."""
    folder = recording / 'feeder'
    sources = {path.name: path for path in (folder / 'labels').glob('*.txt')}
    if not sources:
        return []
    if (folder / 'classes.txt').read_text().splitlines() != [settings.CLASS_NAME, 'Feeder']:
        raise ValueError(f'{folder}: oczekiwano klas pig i Feeder.')
    exported = []
    for image, label, image_hash, _ in samples:
        source = sources.pop(label.name, None)
        if source is None:
            continue
        pigs = label.read_bytes()
        if pigs and not pigs.endswith(b'\n'):
            pigs += b'\n'
        combined = source.read_bytes()
        saved_feeders(combined, pigs, source)
        rows = combined[len(pigs):].splitlines()
        content = b''.join(b'0 ' + b' '.join(row.split()[1:]) + b'\n' for row in rows)
        target = destination / label.name
        target.write_bytes(content)
        exported.append((image, target, image_hash, hashlib.sha256(content).hexdigest()))
    if sources:
        raise ValueError(f'{folder}: etykieta bez zatwierdzonej klatki: {next(iter(sources))}')
    return exported


@contextmanager
def detection_tables(folder):
    """Zapisuj CSV i tablicę JSON strumieniowo, po jednej detekcji."""
    fields = ['source', 'frame', 'class_id', 'class_name', 'confidence', 'x1', 'y1', 'x2', 'y2']
    with (folder / 'detections.csv').open('x', newline='', encoding='utf-8') as table, (
        folder / 'detections.json'
    ).open('x', encoding='utf-8') as document:
        writer = csv.DictWriter(table, fieldnames=fields)
        writer.writeheader()
        document.write('[')
        first = True

        def write(source, frame, result):
            nonlocal first
            for box in result.boxes.cpu().data.tolist():
                x1, y1, x2, y2, confidence, class_id = box
                row = {'source': str(source), 'frame': frame, 'class_id': int(class_id),
                       'class_name': 'feeder', 'confidence': confidence,
                       'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2}
                writer.writerow(row)
                if not first:
                    document.write(',\n')
                json.dump(row, document, ensure_ascii=False)
                first = False

        yield write
        document.write(']\n')


def _verified_feeders(ident):
    from .datasets import approved_labels, recording_samples
    from .frames import extraction_folder

    feeder = extraction_folder(ident) / 'feeder'
    if (feeder / 'classes.txt').read_text().splitlines() != [settings.CLASS_NAME, 'Feeder']:
        raise ValueError(f'{feeder}: niezgodna mapa klas.')
    reference = json.loads((feeder / 'reference.json').read_text())
    if isinstance(reference, list) and reference and isinstance(reference[0], (int, float)):
        reference = [reference]
    if not isinstance(reference, list) or not 1 <= len(reference) <= 2 or any(
        not isinstance(box, list) or len(box) != 4 or not all(type(v) in (int, float) for v in box)
        or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1)
        for box in reference
    ):
        raise ValueError(f'{feeder}: wymagany wzorzec jednego lub dwóch paśników.')

    samples = recording_samples(ident, approved_labels())
    approved = {label.name: label for _, label, _, _ in samples}
    overrides = {}
    confirmed = False
    for path in sorted((feeder / 'labels').glob('*.txt')):
        if path.name not in approved:
            raise ValueError(f'{path}: brak zatwierdzonej klatki.')
        pigs = approved[path.name].read_bytes()
        if pigs and not pigs.endswith(b'\n'):
            pigs += b'\n'
        boxes = saved_feeders(path.read_bytes(), pigs, path)
        # Eksporter zaokrągla współrzędne YOLO do 9 miejsc po przecinku.
        if len(boxes) == len(reference) and all(
            math.isclose(a, b, abs_tol=2e-9) for rect, ref in zip(boxes, reference)
            for a, b in zip(rect, ref)
        ):
            confirmed = True
        overrides[int(path.stem.split('_F')[1])] = boxes
    if not confirmed:
        raise ValueError(f'{feeder}: brak adnotacji potwierdzającej reference.json.')

    return reference, overrides


def manual_layout(source, size, *, recording_id=None, verified=None):
    """Sprawdź źródło raz. Zwróć funkcję wybierającą ramki paśników dla numeru klatki."""
    from pathlib import Path
    from .frames import extraction_folder, read_extraction
    from .io import absolute, digest
    from .recordings import read_registry, source_signature

    source = Path(source).resolve()
    video = recording_id is not None
    ident = recording_id if video else source.parent.name
    folder = extraction_folder(ident)
    plan = read_extraction(ident)
    record = read_registry()[ident]
    snapshot = plan['recording_snapshot']
    config = plan['config']
    if (any(record.get(key) != snapshot.get(key) for key in
            ('farm', 'building', 'pen', 'camera', 'camera_position', 'sha256'))
            or record.get('extraction_roi') != config['roi']
            or record.get('extraction_polygon') != config['polygon']):
        raise ValueError(f'{ident}: zmienione położenie kamery, źródło lub ROI.')

    full = (plan['source_metadata']['frame_width'], plan['source_metadata']['frame_height'])
    x, y, width, height = config['roi'] or (0, 0, *full)
    if min(x, y) < 0 or min(width, height) <= 0 or x + width > full[0] or y + height > full[1]:
        raise ValueError(f'{ident}: ROI poza filmem.')
    if video:
        if source != absolute(record['filepath']) or tuple(size) != full:
            raise ValueError(f'{ident}: inne źródło lub wymiary filmu.')
        if (source_signature(source) != plan['source_signature']
                or record.get('filepath') != snapshot.get('filepath')):
            if not snapshot.get('sha256') or digest(source) != snapshot['sha256']:
                raise ValueError(f'{ident}: film różni się od źródła ekstrakcji.')
    else:
        if (source.parent != folder.resolve() or source.stem not in plan['frames']
                or source.suffix != '.jpg' or tuple(size) != (width, height)):
            raise ValueError(f'{source}: wybierz zweryfikowaną klatkę ekstrakcji tego nagrania.')
        sidecar = json.loads(source.with_suffix('.json').read_text())
        if digest(source) != sidecar['image_sha256']:
            raise ValueError(f'{source}: zmieniony obraz.')
        x = y = 0

    if verified is None:
        reference, overrides = _verified_feeders(ident)
    else:
        if ident not in verified:
            verified[ident] = _verified_feeders(ident)
        reference, overrides = verified[ident]

    def boxes_for(frame):
        boxes = overrides.get(frame if video else sidecar['frame_number'], reference)
        return [dict(id=i, bbox=[x + l*width, y + t*height, x + r*width, y + b*height],
                     confidence=None) for i, (l, t, r, b) in enumerate(boxes, 1)]

    return boxes_for
