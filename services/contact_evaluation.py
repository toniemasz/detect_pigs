"""Ręczne decyzje dla zatwierdzonych ramek świń ze zbioru walidacyjnego."""
import csv
from io import StringIO

import numpy as np
from PIL import Image
from ultralytics.utils.ops import xywh2xyxy

from .contact import assign_contacts
from .datasets import verify_dataset
from .io import digest, write_new
from .xai import box_iou


METHODS = [('A', None)] + [('B', pct / 100) for pct in (1, 5, 10, 15, 20)]


def validation_frames(run):
    verify_dataset(run)
    folder = run / 'dataset'
    frames = {}
    for entry in (folder / 'val.txt').read_text().splitlines():
        image = folder / entry
        label = folder / 'labels/val' / image.with_suffix('.txt').name
        rows = [line.split() for line in label.read_text().splitlines() if line.strip()]
        if any(len(row) != 5 or row[0] != '0' for row in rows):
            raise ValueError(f'{label}: oczekiwano ramek świń klasy 0.')
        with Image.open(image) as photo:
            size = photo.size
        xywh = np.array([row[1:] for row in rows], dtype=float).reshape(-1, 4)
        boxes = xywh2xyxy(xywh) * (size * 2)
        frames[image.stem] = dict(image=image, boxes=boxes.tolist(), image_hash=digest(image),
                                  label_hash=digest(label))
    return frames


def manual_reviews(path, frames):
    """Tylko kompletne, ręcznie opisane klatki. ID 0 potwierdza pustą klatkę."""
    expected = {}
    for frame, info in frames.items():
        ids = range(1, len(info['boxes']) + 1) if info['boxes'] else [0]
        for pig_id in ids:
            expected[frame, pig_id] = (info['image_hash'], info['label_hash'])
    if not path.exists():
        stream = StringIO()
        writer = csv.writer(stream)
        writer.writerow(['frame', 'pig_id', 'image_sha256', 'label_sha256', 'at_feeder'])
        for (frame, pig_id), hashes in expected.items():
            writer.writerow([frame, pig_id, *hashes, ''])
        path.parent.mkdir(parents=True, exist_ok=True)
        write_new(path, stream.getvalue().encode())
    seen = set()
    labels = {name: {} for name in frames}
    with path.open(newline='', encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            key = frame, pig_id = row['frame'], int(row['pig_id'])
            if key in seen or expected.get(key) != (row['image_sha256'], row['label_sha256']):
                raise ValueError(f'{key}: powtórzona lub niezgodna adnotacja.')
            seen.add(key)
            value = row['at_feeder'].strip().lower()
            if value:
                if value not in ('true', 'false') or (pig_id == 0 and value == 'true'):
                    raise ValueError(f'{key}: nieprawidłowa wartość at_feeder.')
                labels[frame][pig_id] = value == 'true'
    if seen != expected.keys():
        raise ValueError('Brak wierszy arkusza walidacji.')
    return {frame: [values[i] for i in range(1, len(frames[frame]['boxes']) + 1)]
            for frame, values in labels.items() if len(values) == max(1, len(frames[frame]['boxes']))}


def match_pigs(pigs, reference):
    """Jednoznaczne pary przy IoU >= 0.5, od największego IoU."""
    candidates = []
    for index, obj in enumerate(pigs):
        for target, iou in enumerate(box_iou(obj['bbox'], reference)):
            if iou >= .5:
                candidates.append((-iou, index, target))
    matches, used = {}, set()
    for _, index, target in sorted(candidates):
        if index not in matches and target not in used:
            matches[index] = target
            used.add(target)
    return matches


def evaluate_frame(pigs, feeders, boxes, truth):
    if len(boxes) != len(truth):
        raise ValueError('Każda świnia referencyjna wymaga decyzji.')
    matches = match_pigs(pigs, boxes)
    counts = []
    for method, threshold in METHODS:
        predicted = assign_contacts(pigs, feeders, method, threshold)
        positives = [i for i, row in enumerate(predicted) if row['at_feeder']]
        tp = sum(i in matches and truth[matches[i]] for i in positives)
        counts.append((tp, len(positives) - tp, sum(truth) - tp))
    return counts
