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
