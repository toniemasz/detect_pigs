"""Ręczne decyzje dla zatwierdzonych ramek świń ze zbioru walidacyjnego."""
import csv
from io import StringIO

import pandas as pd
from filelock import FileLock
import numpy as np
from PIL import Image
from ultralytics.utils.ops import xywh2xyxy

from .contact import assign_contacts
from .datasets import verify_dataset
from .io import atomic_write, digest, write_new


METHODS = [('A', None)] + [('B', pct / 100) for pct in (1, 5, 10, 15, 20)]


def validation_frames(run, part='val'):
    if part not in ('val', 'test'):
        raise ValueError('Ocena wymaga val albo test.')
    verify_dataset(run)
    folder = run / 'dataset'
    frames = {}
    for entry in (folder / f'{part}.txt').read_text().splitlines():
        image = folder / entry
        label = folder / 'labels' / part / image.with_suffix('.txt').name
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


def contact_review_table(path, frames):
    """Uzupełnij arkusz o nowe klatki. Zmienione ramki wymagają nowej decyzji."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + '.lock'):
        table = pd.read_csv(path, dtype=str, keep_default_na=False) if path.exists() else pd.DataFrame()
        old = {}
        for row in table.to_dict('records'):
            key = row['frame'], int(row['pig_id'])
            if key in old:
                raise ValueError(f'{key}: powtórzona adnotacja.')
            old[key] = row
        rows, active = [], set()
        for frame, info in frames.items():
            for pig_id in (range(1, len(info['boxes']) + 1) if info['boxes'] else [0]):
                key = frame, pig_id
                active.add(key)
                row = old.get(key, dict(frame=frame, pig_id=str(pig_id), at_feeder='', status='new')).copy()
                hashes = info['image_hash'], info['label_hash']
                if key in old and (row['image_sha256'], row['label_sha256']) != hashes:
                    row.update(previous_at_feeder=row['at_feeder'], at_feeder='', status='changed')
                row.update(image_sha256=hashes[0], label_sha256=hashes[1], active='true')
                if row['at_feeder']:
                    row['status'] = 'reviewed'
                elif row.get('status') not in ('new', 'changed'):
                    row['status'] = 'new'
                rows.append(row)
        rows.extend(dict(row, active='false', status='excluded') for key, row in old.items() if key not in active)
        table = pd.DataFrame(rows, columns=['frame', 'pig_id', 'at_feeder', 'image_sha256', 'label_sha256', 'active', 'status', 'previous_at_feeder']).fillna('')
        atomic_write(path, table.to_csv(index=False))
    return table


def manual_reviews(path, frames):
    table = contact_review_table(path, frames)
    labels = {name: {} for name in frames}
    for row in table.to_dict('records'):
        if row['active'] != 'true':
            continue
        frame, pig_id = row['frame'], int(row['pig_id'])
        value = row['at_feeder'].strip().lower()
        if value:
            if value not in ('true', 'false') or (pig_id == 0 and value == 'true'):
                raise ValueError(f'{frame}, P{pig_id}: nieprawidłowe at_feeder.')
            labels[frame][pig_id] = value == 'true'
    return {frame: [values[i] for i in range(1, len(frames[frame]['boxes']) + 1)]
            for frame, values in labels.items() if len(values) == max(1, len(frames[frame]['boxes']))}


def match_pigs(pigs, reference):
    """Jednoznaczne pary przy IoU >= 0.5, od największego IoU."""
    candidates = []
    reference = np.asarray(reference, dtype=float).reshape(-1, 4)
    for index, obj in enumerate(pigs):
        box = np.asarray(obj['bbox'], dtype=float)
        intersection = np.maximum(0, np.minimum(box[2:], reference[:, 2:]) - np.maximum(box[:2], reference[:, :2])).prod(axis=1)
        union = np.maximum(0, box[2:] - box[:2]).prod() + np.maximum(0, reference[:, 2:] - reference[:, :2]).prod(axis=1) - intersection
        for target, iou in enumerate(intersection / np.maximum(union, 1e-12)):
            if iou >= .5:
                candidates.append((-iou, index, target))
    matches, used = {}, set()
    for _, index, target in sorted(candidates):
        if index not in matches and target not in used:
            matches[index] = target
            used.add(target)
    return matches


def evaluate_frame(pigs, feeders, boxes, truth, methods=METHODS):
    if len(boxes) != len(truth):
        raise ValueError('Każda świnia referencyjna wymaga decyzji.')
    matches = match_pigs(pigs, boxes)
    counts = []
    for method, threshold in methods:
        predicted = assign_contacts(pigs, feeders, method, threshold)
        positives = [i for i, row in enumerate(predicted) if row['at_feeder']]
        tp = sum(i in matches and truth[matches[i]] for i in positives)
        counts.append((tp, len(positives) - tp, sum(truth) - tp))
    return counts


def check_model_split(run, recordings, metadata, part):
    """Ocena obejmuje kojce niewykorzystane do treningu, a test także do walidacji."""
    import yaml
    from .datasets import pen_key
    from .recordings import read_registry

    path = run / 'dataset/experiment.yaml'
    if path.exists():
        snapshot = yaml.safe_load(path.read_text())
        split = snapshot['recordings']
        trained_metadata = snapshot.get('recording_metadata') or read_registry()
    else:
        snapshot = yaml.safe_load((run / 'config.yaml').read_text())
        split = snapshot['split']
        trained_metadata = snapshot.get('recordings') or read_registry()
    used = split['train'] + (split['val'] if part == 'test' else [])
    pens = {pen_key(ident, trained_metadata) for ident in used}
    overlap = [ident for ident in recordings if ident in used or pen_key(ident, metadata) in pens]
    if overlap:
        raise ValueError(f'{run.name}: brak niezależności oceny dla {", ".join(overlap)}.')
