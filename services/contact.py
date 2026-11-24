"""Kontakt świnia–paśnik z paśnikiem ręcznym lub wykrywanym przez YOLO."""
import csv
import json
import math
from contextlib import contextmanager

import cv2

from .video import load_pig_model
from .xai import detections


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
        for index, (x1, y1, x2, y2, score, _) in enumerate(detections(result).tolist(), 1):
            boxes.append(dict(id=index, bbox=[x1, y1, x2, y2], confidence=score))
        objects.append(boxes)
    if manual is not None:
        objects.append(manual)
    return objects


def rectangle(box):
    x1, y1, x2, y2 = box
    if not all(map(math.isfinite, box)) or x1 >= x2 or y1 >= y2:
        raise ValueError(f'Niepoprawna ramka xyxy: {box}')
    return x1, y1, x2, y2


def assign_contacts(pigs, feeders, method, threshold):
    if method not in ('A', 'B') or (method == 'B' and not 0 < threshold <= 1):
        raise ValueError('Wybierz metodę A lub B z progiem w zakresie (0, 1].')
    zones = [(f['id'], rectangle(f['bbox'])) for f in feeders]
    assigned = []
    for pig in pigs:
        x1, y1, x2, y2 = rectangle(pig['bbox'])
        area = (x2 - x1) * (y2 - y1)
        best_id = None
        best_ratio = 0.0
        for feeder_id, (left, top, right, bottom) in zones:
            width = min(x2, right) - max(x1, left)
            height = min(y2, bottom) - max(y1, top)
            if width < 0 or height < 0:
                continue
            ratio = width * height / area
            if best_id is None or ratio > best_ratio or (ratio == best_ratio and feeder_id < best_id):
                best_id, best_ratio = feeder_id, ratio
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
