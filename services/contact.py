"""Kontakt świnia–paśnik z paśnikiem ręcznym lub wykrywanym przez YOLO."""
import csv
import json
import math
import hashlib
from pathlib import Path
from itertools import islice
from contextlib import contextmanager

import cv2
import numpy as np

from .video import load_pig_model
from .io import atomic_write, digest


def load_models(pig_weights, feeder_weights=None, feeder_source='model'):
    if feeder_source == 'manual':
        return (load_pig_model(pig_weights),)
    if feeder_source != 'model':
        raise ValueError('Wybierz źródło paśnika manual lub model.')
    from ultralytics import YOLO

    if not feeder_weights.is_file():
        raise FileNotFoundError(f'Brak wag feeder z etapu 09: {feeder_weights}')
    feeder = YOLO(str(feeder_weights))
    if feeder.task != 'detect' or feeder.names != {0: 'feeder'}:
        raise ValueError('Oczekiwano detektora z klasą 0 = feeder.')
    return load_pig_model(pig_weights), feeder


def detect_objects(models, image, confidence, *, manual=None):
    objects = []
    for model in models:
        result = model.predict(image, conf=confidence, save=False, verbose=False)[0]
        boxes = []
        for index, (x1, y1, x2, y2, score, _) in enumerate(result.boxes.data.cpu().tolist(), 1):
            boxes.append(dict(id=index, bbox=[x1, y1, x2, y2], confidence=score))
        objects.append(boxes)
    if manual is not None:
        objects.append(manual)
    return objects


def detect_batches(models, images, confidence, *, device='cpu', batch_size=16, size=640, cache=None):
    """Zwracaj ramki w kolejności wejść; cache obejmuje tylko detekcję, nie metodę kontaktu."""
    if batch_size < 1:
        raise ValueError('Wielkość paczki musi być dodatnia.')
    from importlib.metadata import version
    signature = dict(weights=[digest(Path(m.ckpt_path)) for m in models], confidence=confidence,
                     size=size, device=str(device), rect=False, ultralytics=version('ultralytics'))
    source = iter(images)
    while batch := list(islice(source, batch_size)):
        found, missing = {}, []
        for i, image in enumerate(batch):
            pixels = cv2.imread(str(image)) if isinstance(image, (str, Path)) else image
            if pixels is None:
                raise OSError(f'Nie można odczytać {image}')
            fingerprint = hashlib.sha256(pixels.tobytes()).hexdigest()
            key = hashlib.sha256(json.dumps(dict(signature, image=fingerprint, shape=pixels.shape),
                                            sort_keys=True).encode()).hexdigest()
            path = Path(cache) / f'{key}.json' if cache is not None else None
            if path is not None and path.is_file():
                found[i] = json.loads(path.read_text())
            else:
                missing.append((i, pixels, path))
        if missing:
            predictions = [model.predict([row[1] for row in missing], conf=confidence, imgsz=size,
                                         device=device, rect=False, save=False, verbose=False) for model in models]
            for position, (i, _, path) in enumerate(missing):
                groups = [[dict(id=k, bbox=box[:4], confidence=box[4])
                           for k, box in enumerate(results[position].boxes.data.cpu().tolist(), 1)]
                          for results in predictions]
                found[i] = groups
                if path is not None:
                    atomic_write(path, json.dumps(groups))
        for i in range(len(batch)):
            yield found[i]


def rectangle(box):
    x1, y1, x2, y2 = box
    if not all(map(math.isfinite, box)) or x1 >= x2 or y1 >= y2:
        raise ValueError(f'Niepoprawna ramka xyxy: {box}')
    return x1, y1, x2, y2


def assign_contacts(pigs, feeders, method, threshold):
    if method not in ('A', 'B') or (method == 'B' and not 0 < threshold <= 1):
        raise ValueError('Wybierz metodę A lub B z progiem w zakresie (0, 1].')
    zones = sorted([(f['id'], rectangle(f['bbox'])) for f in feeders])
    zone_boxes = np.asarray([box for _, box in zones], dtype=float).reshape(-1, 4)
    assigned = []
    for pig in pigs:
        x1, y1, x2, y2 = rectangle(pig['bbox'])
        area = (x2 - x1) * (y2 - y1)
        best_id, best_ratio = None, 0.0
        if zones:
            overlap = np.minimum([x2, y2], zone_boxes[:, 2:]) - np.maximum([x1, y1], zone_boxes[:, :2])
            touching = (overlap >= 0).all(axis=1)
            ratios = np.where(touching, np.maximum(overlap, 0).prod(axis=1) / area, -1)
            best = int(ratios.argmax())
            if touching[best]:
                best_id, best_ratio = zones[best][0], float(ratios[best])
        contact = best_id is not None and (method == 'A' or best_ratio >= threshold)
        assigned.append(dict(pig, at_feeder=contact, feeder_id=best_id if contact else None,
                             overlap_ratio=best_ratio))
    return assigned


def draw_objects(image, pigs, feeders):
    canvas = image.copy()
    for group, objects in [('F', feeders), ('P', pigs)]:
        for obj in objects:
            color = (255, 180, 0) if group == 'F' else (30, 120, 255)
            x1, y1, x2, y2 = map(round, obj['bbox'])
            text = f"{group}{obj['id']}"
            if obj.get('at_feeder'):
                color = (0, 200, 0)
                text += f" -> F{obj['feeder_id']}"
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)
            cv2.putText(canvas, text, (x1, max(18, y1)), cv2.FONT_HERSHEY_SIMPLEX, .7, color, 2)
    return canvas


@contextmanager
def contact_files(folder):
    fields = ['source', 'frame', 'object', 'id', 'x1', 'y1', 'x2', 'y2', 'confidence',
              'at_feeder', 'feeder_id', 'overlap_ratio']
    with (folder / 'contacts.csv').open('x', newline='') as table, (folder / 'contacts.json').open('x') as data:
        writer = csv.DictWriter(table, fieldnames=fields)
        writer.writeheader()
        data.write('[')
        first = True

        def write(source, frame, pigs, feeders):
            nonlocal first
            for kind, objects in [('pig', pigs), ('feeder', feeders)]:
                for obj in objects:
                    row = dict(obj)
                    coords = row.pop('bbox')
                    row.update(zip(('x1', 'y1', 'x2', 'y2'), coords))
                    writer.writerow(dict(row, source=source, frame=frame, object=kind))
            if not first:
                data.write(',\n')
            json.dump(dict(source=str(source), frame=frame, pigs=pigs, feeders=feeders), data)
            first = False

        yield write
        data.write(']\n')
