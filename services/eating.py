"""Przypadki kontaktu z etapu 10 i wspólne dane do klasyfikacji jedzenia."""
import csv
from itertools import groupby
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageOps

from configs import settings
from .contact import rectangle
from .datasets import dataset_reference, load_dataset, saved_split
from .io import absolute, write_new
from .recordings import read_registry


CLASSES = ('eating', 'not_eating', 'unknown')
VARIANTS = ('pig_only', 'pig_feeder')
KEY = ('recording_id', 'frame_id', 'pig_id')


def collect_cases(runs, photo_ids=None):
    """Zachowaj identyfikatory detekcji z jednego przebiegu etapu 10 na klatkę."""
    records = read_registry()
    videos = {(settings.ROOT / Path(row['filepath']).expanduser()).resolve(): ident for ident, row in records.items()
              if row.get('filepath')}
    photo_ids = {absolute(path): ids for path, ids in (photo_ids or {}).items()}
    cases = []
    seen = set()
    parameters = None
    for run in runs:
        run = Path(run)
        config = json.loads((run / 'parameters.json').read_text())
        if parameters is None:
            parameters = config
        # Starsze parametry zachowują oryginalną postać w zatwierdzonych sesjach review.
        if {'feeder_source': 'model', **parameters} != {'feeder_source': 'model', **config}:
            raise ValueError('Wybierz wyniki etapu 10 z tymi samymi modelami i parametrami kontaktu.')
        for frame in json.loads((run / 'contacts.json').read_text()):
            pigs = [pig for pig in frame['pigs'] if pig['at_feeder'] is True]
            if not pigs:
                continue
            path = Path(frame['source']).resolve()
            number = frame['frame']
            video = path in videos
            if video:
                ident, frame_id = videos[path], f'{videos[path]}_F{number:08d}'
            elif path in photo_ids:
                ident, frame_id = photo_ids[path]
            else:
                ident, frame_id = path.parent.name, path.stem
                if path.parent != (settings.DATA / 'frames' / ident).resolve():
                    raise ValueError(f'{path}: podaj recording_id i frame_id w PHOTO_IDS.')
            if ident not in records or not frame_id.startswith(ident + '_F') or not frame_id[len(ident)+2:].isdigit():
                raise ValueError(f'Nieprawidłowe ID źródłowe: {ident}, {frame_id}')
            if (ident, frame_id) in seen:
                raise ValueError(f'{frame_id}: ta sama klatka pochodzi z kilku wyników.')
            seen.add((ident, frame_id))
            feeders = {obj['id']: obj['bbox'] for obj in frame['feeders']}
            pig_ids = set()
            for pig in pigs:
                if type(pig['id']) is not int or pig['id'] < 1 or pig['id'] in pig_ids:
                    raise ValueError(f'{frame_id}: nieprawidłowy identyfikator świni.')
                pig_ids.add(pig['id'])
                cases.append(dict(recording_id=ident, frame_id=frame_id, pig_id=pig['id'],
                                  source=str(path), video=video, frame=number, pig=pig['bbox'],
                                  feeder=feeders[pig['feeder_id']], feeder_id=pig['feeder_id']))
    if not cases:
        raise ValueError('Brak przypadków at_feeder=true. Wskaż katalogi predykcji etapu 10.')
    return sorted(cases, key=lambda c: tuple(c[k] for k in KEY)), parameters


def read_frame(case):
    path = case['source']
    if case['video']:
        cap = cv2.VideoCapture(path)
        try:
            index = case['frame']
            if index and (not cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                          or round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != index):
                raise OSError(f'{path}: nie można przejść do klatki {index}.')
            ok, frame = cap.read()
            if not ok:
                raise OSError(f'{path}: brak klatki {index}.')
        finally:
            cap.release()
    else:
        frame = cv2.imread(path)
        if frame is None:
            raise OSError(f'Nie można odczytać {path}')
    return frame


def crops(frame, pig, feeder):
    """A: sama świnia. B: lokalny fragment przypisanego paśnika i obrys celu."""
    height, width = frame.shape[:2]
    def bounds(box):
        x, y, r, b = rectangle(box)
        x, y = max(0, math.floor(x)), max(0, math.floor(y))
        r, b = min(width, math.ceil(r)), min(height, math.ceil(b))
        if x >= r or y >= b:
            raise ValueError('Ramka leży poza obrazem.')
        return x, y, r, b

    x, y, r, b = bounds(pig)
    fx, fy, fr, fb = bounds(feeder)
    dx, dy = max(1, round((r-x)*.3)), max(1, round((b-y)*.3))
    margin = max(2, round(min(r-x, b-y)*.05))
    left = max(0, max(x-dx, min(x, fx)) - margin)
    top = max(0, max(y-dy, min(y, fy)) - margin)
    right = min(width, min(r+dx, max(r, fr)) + margin)
    bottom = min(height, min(b+dy, max(b, fb)) + margin)
    context = frame[top:bottom, left:right].copy()
    cv2.rectangle(context, (x-left, y-top), (r-left-1, b-top-1), (0, 215, 255), 2)
    return {'pig_only': frame[y:b, x:r], 'pig_feeder': context}


def classifier_image(crop, size):
    rgb = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    return ImageOps.pad(rgb, (size, size), method=Image.Resampling.BILINEAR)


def prepare_review(folder, cases, parameters):
    from io import StringIO

    folder.mkdir(parents=True, exist_ok=True)
    write_new(folder / 'cases.json', json.dumps(dict(parameters=parameters, cases=cases),
                                                ensure_ascii=False, indent=2).encode())
    path = folder / 'review.csv'
    if not path.exists():
        stream = StringIO()
        writer = csv.writer(stream)
        writer.writerow([*KEY, 'label', 'approved'])
        for case in cases:
            writer.writerow([*(case[k] for k in KEY), '', ''])
        write_new(path, stream.getvalue().encode())
    return path


def approved_cases(folder):
    cases = json.loads((folder / 'cases.json').read_text())['cases']
    expected = {tuple(str(c[k]) for k in KEY): c for c in cases}
    seen, approved = set(), []
    with (folder / 'review.csv').open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[k] for k in KEY)
            if key not in expected or key in seen:
                raise ValueError(f'Nieznany lub powtórzony przypadek: {key}')
            seen.add(key)
            decision = row['approved'].strip().lower()
            if decision not in ('', 'false', 'true'):
                raise ValueError(f'{key}: approved musi być true, false lub puste.')
            if decision == 'true':
                label = row['label'].strip()
                if label not in CLASSES:
                    raise ValueError(f'{key}: zatwierdzenie wymaga jednej z trzech klas.')
                approved.append(dict(expected[key], label=label))
    if seen != expected.keys():
        raise ValueError('Brak wierszy w arkuszu oznaczeń.')
    return sorted(approved, key=lambda c: tuple(c[k] for k in KEY))


def export_dataset(review, destination, size=224, *, dataset_name='jasne_v1', dataset_version=None):
    if destination.exists():
        raise FileExistsError(destination)
    selected = load_dataset(dataset_name, dataset_version)
    frames = {Path(sample['image']).stem for samples in selected['samples'].values() for sample in samples}
    approved = approved_cases(review)
    cases = [case for case in approved if case['frame_id'] in frames]
    print(f'Wybrano {len(cases)} z {len(approved)} zatwierdzonych przypadków według wersji zbioru.')
    split = saved_split((case['recording_id'] for case in cases),
                        dataset_name=dataset_name, dataset_version=selected['version'])
    parts = {ident: part for part, ids in split.items() for ident in ids}
    for case in cases:
        if case['recording_id'] not in parts:
            raise ValueError(f"Przypisz {case['recording_id']} do części zbioru.")
        case['split'] = parts[case['recording_id']]
        case['file'] = f"{case['frame_id']}_P{case['pig_id']}.png"
    if selected['purpose'] == 'training' and {c['label'] for c in cases if c['split'] == 'train'} != set(CLASSES):
        raise ValueError('Trening wymaga zatwierdzonych przykładów wszystkich trzech klas.')
    if any(not any(c['split'] == p for c in cases) for p in ('val', 'test') if selected['recordings'][p]):
        raise ValueError('Walidacja i test wymagają zatwierdzonych przykładów.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp)
        for variant in VARIANTS:
            for part in split:
                for label in CLASSES:
                    (stage / variant / part / label).mkdir(parents=True)
        for _, group in groupby(cases, key=lambda c: c['frame_id']):
            group = list(group)
            frame = read_frame(group[0])
            for case in group:
                for variant, crop in crops(frame, case['pig'], case['feeder']).items():
                    path = stage / variant / case['split'] / case['label'] / case['file']
                    classifier_image(crop, size).save(path)
        parameters = json.loads((review / 'cases.json').read_text())['parameters']
        manifest = dict(size=size, split=split, contact=parameters, cases=cases,
                        purpose=selected['purpose'], **dataset_reference(selected))
        (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2))
        destination.mkdir()
        try:
            stage.rename(destination)
        except OSError:
            destination.rmdir()
            raise
    return destination


def probabilities(model, images, size):
    names = model.names
    if model.task != 'classify' or sorted(names.values()) != sorted(CLASSES):
        raise ValueError('Wybierz klasyfikator eating, not_eating, unknown.')
    order = [next(i for i, name in names.items() if name == label) for label in CLASSES]
    results = model.predict(images, imgsz=size, verbose=False, save=False)
    return np.array([r.probs.data.cpu().numpy()[order] for r in results])


def decisions(scores, threshold):
    if not 0 <= threshold <= 1:
        raise ValueError('Próg musi należeć do [0, 1].')
    scores = np.asarray(scores)
    best = scores.argmax(axis=1)
    confidence = scores.max(axis=1)
    rejected = confidence < threshold
    labels = np.array(CLASSES)[best]
    labels[rejected] = 'unknown'
    return labels, confidence, rejected
