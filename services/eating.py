"""Przypadki kontaktu z etapu 10 i wspólne dane do klasyfikacji jedzenia."""
import csv
import hashlib
import json
import math
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pandas as pd
from filelock import FileLock
from PIL import Image, ImageOps

from configs import settings
from .contact import rectangle
from .datasets import dataset_reference, load_dataset, saved_split
from .io import absolute, atomic_write, digest, write_new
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
    processed_frames = []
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
            processed_frames.append(frame_id)
            if not pigs:
                continue
            fingerprint = ({'frame_sha256': hashlib.sha256(read_frame(dict(source=str(path), video=True, frame=number)).tobytes()).hexdigest()}
                           if video else {'image_sha256': digest(path)})
            feeders = {obj['id']: obj['bbox'] for obj in frame['feeders']}
            pig_ids = set()
            for pig in pigs:
                if type(pig['id']) is not int or pig['id'] < 1 or pig['id'] in pig_ids:
                    raise ValueError(f'{frame_id}: nieprawidłowy identyfikator świni.')
                pig_ids.add(pig['id'])
                cases.append(dict(recording_id=ident, frame_id=frame_id, pig_id=pig['id'],
                                  source=str(path), video=video, frame=number, pig=pig['bbox'],
                                  feeder=feeders[pig['feeder_id']], feeder_id=pig['feeder_id'],
                                  frame_pigs=frame['pigs'], frame_feeders=frame['feeders'], **fingerprint))
    if parameters is None:
        raise ValueError('Wskaż katalogi kontaktu zawierające contacts.json i parameters.json.')
    return sorted(cases, key=lambda c: tuple(c[k] for k in KEY)), dict(parameters, _frames=processed_frames)


def read_frame(case):
    path = str(settings.ROOT / case['source'])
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
        if case.get('image_sha256') and digest(Path(path)) != case['image_sha256']:
            raise ValueError(f'{path}: obraz zmienił się od przygotowania przypadku.')
        frame = cv2.imread(path)
        if frame is None:
            raise OSError(f'Nie można odczytać {path}')
    if case['video'] and case.get('frame_sha256') and hashlib.sha256(frame.tobytes()).hexdigest() != case['frame_sha256']:
        raise ValueError(f'{path}: klatka filmu zmieniła się od przygotowania przypadku.')
    return frame


def crops(frame, pig, feeder, *, margins=None,
          include_feeder=False, mark_target=False):

    height, width = frame.shape[:2]

    def bounds(box):
        x, y, r, b = rectangle(box)
        x, y = max(0, math.floor(x)), max(0, math.floor(y))
        r, b = min(width, math.ceil(r)), min(height, math.ceil(b))

        if x >= r or y >= b:
            raise ValueError("Ramka leży poza obrazem.")

        return x, y, r, b

    x, y, r, b = bounds(pig)
    fx, fy, fr, fb = bounds(feeder)

    if margins is not None:

        def make_crop(box):
            left, top, right, bottom = bounds(box)
            image = frame[top:bottom, left:right].copy()

            if mark_target:
                cv2.rectangle(
                    image,
                    (x-left, y-top),
                    (r-left-1, b-top-1),
                    (0, 215, 255),
                    2
                )

            return image

        views = {}

        for margin in margins:
            dx = (r - x) * margin
            dy = (b - y) * margin

            name = "pig_only" if margin == 0 else f"margin_{margin}"

            views[name] = make_crop([
                x - dx,
                y - dy,
                r + dx,
                b + dy
            ])

        if include_feeder:
            views["full_feeder"] = make_crop([
                min(x, fx),
                min(y, fy),
                max(r, fr),
                max(b, fb)
            ])

        return views

    dx = max(1, round((r-x)*.3))
    dy = max(1, round((b-y)*.3))
    margin = max(2, round(min(r-x, b-y)*.05))

    left = max(0, max(x-dx, min(x, fx)) - margin)
    top = max(0, max(y-dy, min(y, fy)) - margin)
    right = min(width, min(r+dx, max(r, fr)) + margin)
    bottom = min(height, min(b+dy, max(b, fb)) + margin)

    context = frame[top:bottom, left:right].copy()

    cv2.rectangle(
        context,
        (x-left, y-top),
        (r-left-1, b-top-1),
        (0, 215, 255),
        2
    )

    return {
        "pig_only": frame[y:b, x:r],
        "pig_feeder": context
    }


def classifier_image(crop, size):
    rgb = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    return ImageOps.pad(rgb, (size, size), method=Image.Resampling.BILINEAR)


def case_image(frame, case, *, size, variant, mark_target=False):
    """Przygotuj pojedynczy wycinek tak samo jak wejście treningu."""
    if variant in VARIANTS and not mark_target:
        views = crops(frame, case['pig'], case['feeder'])
    else:
        margin = 0 if variant in ('pig_only', 'full_feeder') else float(variant.removeprefix('margin_'))
        views = crops(frame, case['pig'], case['feeder'], margins=[margin],
                      include_feeder=variant == 'full_feeder', mark_target=mark_target)
    return classifier_image(views[variant], size)


def case_signature(case, parameters):
    fields = ('recording_id', 'frame_id', 'pig_id', 'source', 'video', 'frame',
              'pig', 'feeder', 'feeder_id', 'image_sha256', 'frame_sha256')
    content = dict(case={key: case.get(key) for key in fields}, parameters=parameters)
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def prepare_review(folder, cases, parameters):
    """Dopisuj nowe przypadki; zmiany unieważniają decyzję, zachowując jej historię."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    frames = set(parameters.get('_frames', [c['frame_id'] for c in cases]))
    parameters = {k: v for k, v in parameters.items() if k != '_frames'}
    path = folder / 'review.csv'
    with FileLock(str(folder / '.review.lock')):
        previous = json.loads((folder / 'cases.json').read_text()) if (folder / 'cases.json').exists() else {}
        old_cases = {tuple(str(c[k]) for k in KEY): c for c in previous.get('cases', [])}
        old_rows = {}
        if path.exists():
            for row in pd.read_csv(path, dtype=str, keep_default_na=False).to_dict('records'):
                key = tuple(row[k] for k in KEY)
                if key in old_rows or key not in old_cases:
                    raise ValueError(f'{key}: powtórzony lub nieznany wiersz oznaczeń.')
                old_rows[key] = row
        for key, row in old_rows.items():
            if row.get('case_sha256') and row['case_sha256'] != case_signature(old_cases[key], previous['parameters']):
                raise ValueError('Arkusz i przypadki mają różne wersje. Nie nadpisano decyzji.')
        incoming = {tuple(str(c[k]) for k in KEY): dict(c) for c in cases}
        if len(incoming) != len(cases):
            raise ValueError('Powtórzone przypadki wejściowe.')
        changed_parameters = bool(previous) and previous['parameters'] != parameters
        merged, rows = [], []
        history = previous.get('history', [])
        for key in sorted(old_cases.keys() | incoming.keys()):
            case = incoming.get(key, old_cases.get(key)).copy()
            active = key in incoming or (case.get('active', True) and case['frame_id'] not in frames and not changed_parameters)
            signature = case_signature(case, parameters)
            old = old_cases.get(key)
            old_signature = case_signature(old, previous['parameters']) if old else None
            row = dict(old_rows.get(key, dict(zip(KEY, key), label='', approved='')))
            if old and old_signature != signature:
                if row.get('label'):
                    history.append(dict(case=old, decision=row, parameters=previous['parameters']))
                row.update(previous_label=row.get('label', ''), label='', approved='', status='changed')
            else:
                row['status'] = row.get('status') if row.get('status') in ('new', 'changed', 'reviewed') else 'new'
            if row.get('approved', '').lower() == 'true':
                row['status'] = 'reviewed'
            case.update(active=active, case_sha256=signature)
            row.update(case_sha256=signature, active=str(active).lower())
            if not active:
                row['status'] = 'excluded'
            merged.append(case)
            rows.append(row)
        columns = [*KEY, 'label', 'approved', 'case_sha256', 'status', 'active', 'previous_label']
        atomic_write(path, pd.DataFrame(rows, columns=columns).fillna('').to_csv(index=False))
        atomic_write(folder / 'cases.json', json.dumps(dict(schema_version=2, parameters=parameters,
                     cases=merged, history=history), ensure_ascii=False, indent=2))
    return path


def approved_cases(folder):
    payload = json.loads((folder / 'cases.json').read_text())
    expected = {tuple(str(c[k]) for k in KEY): c for c in payload['cases']}
    rows = pd.read_csv(folder / 'review.csv', dtype=str, keep_default_na=False)
    seen, approved = set(), []
    for row in rows.to_dict('records'):
        key = tuple(row[k] for k in KEY)
        if key not in expected or key in seen:
            raise ValueError(f'Nieznany lub powtórzony przypadek: {key}')
        seen.add(key)
        case = expected[key]
        if payload.get('schema_version', 1) >= 2 and row['case_sha256'] != case_signature(case, payload['parameters']):
            raise ValueError(f'{key}: wiersz pochodzi z innej wersji przypadku.')
        decision = row['approved'].strip().lower()
        if decision not in ('', 'false', 'true'):
            raise ValueError(f'{key}: approved musi być true, false lub puste.')
        if decision == 'true' and case.get('active', True):
            label = row['label'].strip()
            if label not in CLASSES:
                raise ValueError(f'{key}: zatwierdzenie wymaga jednej z trzech klas.')
            approved.append(dict(case, label=label))
    if seen != expected.keys():
        raise ValueError('Brak wierszy w arkuszu oznaczeń.')
    return sorted(approved, key=lambda c: tuple(c[k] for k in KEY))


BINARY_TARGET = {'not_eating': 0, 'eating': 1}


def freeze_cases(review, destination, dataset_name, dataset_version, *, validation_recording=None):
    """Zapisz wersję decyzji oraz podział. Kolejne treningi czytają tylko ten plik."""
    from .datasets import classification_split, pen_key

    if destination.is_file():
        saved = json.loads(destination.read_text(encoding='utf-8'))
        source = saved['source_dataset']
        if (source['dataset_name'] != dataset_name or dataset_version not in (None, source.get('dataset_version'))
                or saved['review'] != Path(review).name or saved['validation_recording'] != validation_recording):
            raise ValueError('Parametry źródła lub podziału różnią się od zapisanej wersji. Wybierz nowy manifest.')
        return destination
    dataset = load_dataset(dataset_name, dataset_version)
    records = dataset['recording_metadata']
    split, parts, pens = classification_split(dataset, validation_recording)
    frames = {(i, Path(s['image'].replace('\\', '/')).stem): s
              for i in parts for s in dataset['samples'][i]}
    cases, seen, verified = [], {}, set()
    with FileLock(Path(review) / '.review.lock'):
        approved = approved_cases(review)
        contact = json.loads((Path(review) / 'cases.json').read_text())['parameters']
    for field in ('pig_model', 'feeder_model'):
        if contact.get(field):
            path = Path(contact[field])
            if path.is_relative_to(settings.ROOT):
                contact[field] = path.relative_to(settings.ROOT).as_posix()
    for case in approved:
        sample = frames.get((case['recording_id'], case['frame_id']))
        if sample is None:
            continue
        part = parts[case['recording_id']]
        checksum = case.get('frame_sha256' if case['video'] else 'image_sha256')
        if not checksum or (not case['video'] and checksum != sample['image_sha256']):
            raise ValueError(f"{case['frame_id']}: niezgodne źródło zatwierdzenia.")
        if seen.setdefault(checksum, part) != part:
            raise ValueError('Ta sama klatka występuje w różnych częściach.')
        source = (Path(records[case['recording_id']]['filepath']) if case['video']
                  else Path(sample['image'].replace('\\', '/')))
        portable = (settings.ROOT / source).absolute().relative_to(settings.ROOT).as_posix()
        if not re.fullmatch(r'[\w-]+_F[0-9]+', case['frame_id']) or type(case['pig_id']) != int:
            raise ValueError('Nieprawidłowy identyfikator przypadku.')
        if (portable, case['frame'], checksum) not in verified:
            read_frame(dict(case, source=portable))
            verified.add((portable, case['frame'], checksum))
        row = {k: case[k] for k in (*KEY, 'frame', 'video', 'pig', 'feeder', 'label')}
        cases.append(dict(row, source=portable, split=part, approved=True,
                          case_id=f"{case['frame_id']}_P{case['pig_id']}", **{
                              'frame_sha256' if case['video'] else 'image_sha256': checksum}))
    if not cases:
        raise ValueError('Brak zatwierdzonych przypadków w wybranym zbiorze.')
    manifest = dict(schema_version=1, source_dataset=dataset_reference(dataset), review=Path(review).name,
                    purpose=dataset['purpose'], contact=contact, split=split, pens={i: pen_key(i, records) for i in parts},
                    validation_recording=validation_recording, approved_in_review=len(approved), cases=cases)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(destination.parent / '.versions.lock'):
        previous = [p for p in destination.parent.glob('v*.json') if re.fullmatch(r'v[1-9][0-9]*', p.stem)
                    and p != destination]
        for path in previous:
            older = json.loads(path.read_text(encoding='utf-8'))
            assignments = {tuple(older['pens'][i]): part for part, ids in older['split'].items() for i in ids}
            if any(assignments.get(pen) not in (None, part) for pen, part in pens.items()):
                raise ValueError('Zmieniono przypisanie kojca. Użyj osobnej nazwy protokołu.')
        write_new(destination, json.dumps(manifest, ensure_ascii=False, indent=2).encode())
    return destination


def classification_cases(manifest, classes='binary'):
    frozen = json.loads(manifest.read_text(encoding='utf-8'))
    if frozen['schema_version'] != 1:
        raise ValueError('Nieobsługiwana wersja manifestu klasyfikacji.')
    ids = set()
    for case in frozen['cases']:
        ident = case['case_id']
        if (not re.fullmatch(r'[\w-]+_F[0-9]+_P[0-9]+', ident) or ident in ids
                or case['split'] not in ('train', 'val', 'test')
                or case['recording_id'] not in frozen['split'][case['split']]
                or case['label'] not in CLASSES or case['approved'] is not True):
            raise ValueError(f'{ident}: niezgodny przypadek klasyfikacyjny.')
        ids.add(ident)
    mapping = BINARY_TARGET if classes == 'binary' else {name: i for i, name in enumerate(CLASSES)}
    if classes not in ('binary', 'three_class'):
        raise ValueError('Wybierz binary lub three_class.')
    rows = [dict(c, target=mapping[c['label']]) for c in frozen['cases']
            if c['approved'] and c['label'] in mapping]
    if frozen['purpose'] == 'training' and any(c['split'] == 'train' for c in rows):
        train = {r['target'] for r in rows if r['split'] == 'train'}
        val = {r['target'] for r in rows if r['split'] == 'val'}
        if train != set(mapping.values()) or (len(val) > 0 and classes == 'binary' and len(val) != 2):
            raise ValueError('Sprawdź pokrycie klas w treningu i walidacji.')
    if not rows:
        raise ValueError('Brak zatwierdzonych przypadków wybranych klas.')
    frame = pd.DataFrame(rows)
    frame.attrs['purpose'] = frozen['purpose']
    return frame


def prepare_input(manifest, *, size, variant, mark_target=False, train_ids=None, classes='binary', previous=None):
    """Odtwórz dokładną reprezentację YOLO z zamrożonej wersji przypadków."""
    from io import BytesIO

    root = settings.ROOT / 'results'
    cases = classification_cases(manifest, classes)
    if train_ids is not None:
        selected = set(train_ids)
        train = cases[cases.split == 'train']
        if len(selected) != len(train_ids) or selected - set(train.case_id):
            raise ValueError('Podzbiór zawiera powtórzone lub nieznane przypadki treningowe.')
        cases = cases[(cases.split != 'train') | cases.case_id.isin(selected)]
    if train_ids is not None and len(set(cases[cases.split == 'train'].target)) != cases.target.nunique():
        raise ValueError('Podzbiór treningowy wymaga obu klas.')
    representation = dict(version=1, size=size, variant=variant, mark_target=mark_target, classes=classes)
    identity = dict(task='eating', dataset_name=manifest.parent.name, dataset_version=manifest.stem,
                    dataset_sha256=digest(manifest), manifest=(manifest.relative_to(settings.ROOT).as_posix() if manifest.is_relative_to(settings.DATA)
                              else manifest.relative_to(root).as_posix()),
                    representation=representation, purpose=cases.attrs['purpose'],
                    classes=BINARY_TARGET if classes == 'binary' else {label: i for i, label in enumerate(CLASSES)})
    if manifest.is_relative_to(settings.DATA / 'datasets'):
        identity.pop('dataset_version', None)
    if train_ids is not None:
        identity['train_ids'] = sorted(train_ids)
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    recipe_name = f'{variant}_{size}' + ('_target' if mark_target else '') + ('_3klasy' if classes == 'three_class' else '')
    if train_ids is not None:
        recipe_name += f'_train_{len(train_ids)}'
    folder = settings.DATA / 'datasets/jedzenie/wejscia' / manifest.parent.name / recipe_name
    folder.mkdir(parents=True, exist_ok=True)
    expected = {}
    checksums = {}
    reusable = {}
    if previous is not None:
        old = json.loads((Path(previous) / 'manifest.json').read_text(encoding='utf-8'))
        if old['size'] == size and variant in VARIANTS and not mark_target:
            reusable = {tuple(c[k] for k in KEY): c for c in old['cases']}
    with FileLock(folder / '.prepare.lock'):
        for case in cases.to_dict('records'):
            source_hash = case['frame_sha256'] if case['video'] else case['image_sha256']
            key = [source_hash, case['pig'], case['feeder'], size, variant, mark_target, representation['version']]
            signature = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
            cache = settings.DATA / 'cache/eating/crops' / signature[:2] / signature
            cache.mkdir(parents=True, exist_ok=True)
            image = cache / 'crop.png'
            receipt = cache / 'sha256'
            with FileLock(cache / '.lock'):
                prior = reusable.get(tuple(case[k] for k in KEY))
                if not receipt.exists() and prior and prior.get('crop_sha256', {}).get(variant):
                    hash_key = 'frame_sha256' if case['video'] else 'image_sha256'
                    if all(case.get(k) == prior.get(k) for k in ('pig', 'feeder', hash_key)):
                        old_crop = Path(previous) / variant / prior['split'] / prior['label'] / prior['file']
                        if digest(old_crop) != prior['crop_sha256'][variant]:
                            raise ValueError(f'{old_crop}: zmieniony wycinek wcześniejszego eksportu.')
                        write_new(image, old_crop.read_bytes())
                        atomic_write(receipt, prior['crop_sha256'][variant])
                if not receipt.exists():
                    frame = read_frame(case)
                    buffer = BytesIO()
                    case_image(frame, case, size=size, variant=variant, mark_target=mark_target).save(buffer, format='PNG')
                    write_new(image, buffer.getvalue())
                    atomic_write(receipt, digest(image))
                checksum = receipt.read_text()
                if digest(image) != checksum:
                    raise ValueError(f'{image}: uszkodzony cache.')
            if checksums.setdefault(checksum, case['split']) != case['split']:
                raise ValueError('Ten sam wycinek występuje w różnych częściach.')
            category = str(case['target']) if classes == 'binary' else case['label']
            target = folder / case['split'] / category / (case['case_id'] + '.png')
            if target in expected:
                raise ValueError(f'{target}: powtórzony identyfikator przypadku.')
            expected[target] = checksum
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                os.link(image, target)
            elif digest(target) != checksum:
                raise ValueError(f'{target}: zmieniony wycinek.')
        from ultralytics.data.utils import IMG_FORMATS
        actual = {p for p in folder.rglob('*') if p.suffix[1:].lower() in IMG_FORMATS}
        if expected.keys() != actual:
            raise ValueError(f'{folder}: pliki spoza zamrożonego zbioru.')
    identity['counts'] = cases.split.value_counts().to_dict()
    identity['input_sha256'] = hashlib.sha256(json.dumps(
        sorted((p.relative_to(folder).as_posix(), checksum) for p, checksum in expected.items())).encode()).hexdigest()
    write_new(folder / 'identity.json', json.dumps(identity, sort_keys=True).encode())
    return folder, identity


def export_dataset(review, destination, size=224, *, dataset_name='jasne_v1', dataset_version=None,
                   previous=None, frozen=None):
    """Eksport zgodny z notebookami trzyklasowymi oraz ich historycznym układem katalogów."""
    if destination.exists():
        raise FileExistsError(destination)
    root = settings.ROOT / 'results'
    if frozen is None:
        frozen = root / 'frozen/eating' / destination.name / 'v1.json'
    if not frozen.exists():
        freeze_cases(review, frozen, dataset_name, dataset_version)
    source = json.loads(frozen.read_text(encoding='utf-8'))
    cases = [dict(c, file=c['case_id'] + '.png', crop_sha256={}) for c in source['cases']]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / 'dataset'
        for variant in VARIANTS:
            folder, identity = prepare_input(frozen, size=size, variant=variant, classes='three_class', previous=previous)
            for case in cases:
                relative = Path(case['split']) / case['label'] / case['file']
                target = stage / variant / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                os.link(folder / relative, target)
                case['crop_sha256'][variant] = digest(target)
        manifest = dict(schema_version=3, size=size, split=source['split'], cases=cases,
                        contact=source['contact'], purpose=source['purpose'], **source['source_dataset'],
                        frozen=identity['manifest'], frozen_sha256=identity['dataset_sha256'],
                        recording_metadata={k: dict(zip(('farm', 'building', 'pen'), v))
                                            for k, v in source['pens'].items()})
        write_new(stage / 'manifest.json', json.dumps(manifest, indent=2).encode())
        if destination.exists():
            raise FileExistsError(destination)
        stage.rename(destination)
    return destination


def verify_export(dataset, manifest, variants, recordings):
    split = manifest['split']
    parts_by_recording, parts_by_pen, parts_by_image, parts_by_source = {}, {}, {}, {}
    for part, ids in split.items():
        for ident in ids:
            pen = tuple(str(recordings[ident].get(k) or '').strip() for k in ('farm', 'building', 'pen'))
            if not all(pen):
                raise ValueError(f'{ident}: brak metadanych kojca.')
            if parts_by_recording.setdefault(ident, part) != part or parts_by_pen.setdefault(pen, part) != part:
                raise ValueError('Nagranie lub kojec występuje w różnych częściach.')
    if {c['label'] for c in manifest['cases'] if c['split'] == 'train'} != set(CLASSES):
        raise ValueError('Trening wymaga zatwierdzonych przykładów wszystkich klas.')
    if not split['train'] or not split['val']:
        raise ValueError('Trening wymaga części train i val.')
    for variant in variants:
        for case in manifest['cases']:
            if case['label'] not in CLASSES or case['recording_id'] not in split[case['split']]:
                raise ValueError('Przypadek ma niezgodną klasę lub podział.')
            source_hash = case.get('image_sha256') or case.get('frame_sha256')
            if source_hash and parts_by_source.setdefault(source_hash, case['split']) != case['split']:
                raise ValueError('To samo zdjęcie źródłowe występuje w różnych częściach.')
            path = dataset / variant / case['split'] / case['label'] / case['file']
            checksum = digest(path)
            if case.get('crop_sha256') and checksum != case['crop_sha256'][variant]:
                raise ValueError(f'{path}: zmieniono wycinek.')
            if parts_by_image.setdefault(checksum, case['split']) != case['split']:
                raise ValueError('Identyczny wycinek występuje w różnych częściach.')
        expected = {str(Path(c['split']) / c['label'] / c['file']) for c in manifest['cases']}
        actual = {str(p.relative_to(dataset / variant)) for p in (dataset / variant).glob('*/*/*') if p.is_file() and p.suffix.lower() in {'.png','.jpg','.jpeg','.bmp','.webp'}}
        if actual != expected:
            raise ValueError(f'{variant}: pliki nie odpowiadają manifestowi.')
    if any(not c.get('crop_sha256') for c in manifest['cases']):
        print('Historyczny manifest: brak zapisanych sum części wycinków; bieżące pliki sprawdzono pod kątem powtórzeń.')


def probabilities(model, images, size, *, device=None, batch_size=32, cache=None):
    """Wspólna kolejność klas, paczki i opcjonalne ponowne użycie wyników."""
    from importlib.metadata import version
    names = model.names
    if model.task != 'classify' or sorted(names.values()) != sorted(CLASSES):
        raise ValueError('Wybierz klasyfikator eating, not_eating, unknown.')
    if batch_size < 1:
        raise ValueError('Wielkość paczki musi być dodatnia.')
    images = [images] if isinstance(images, (str, Path, Image.Image, np.ndarray)) else list(images)
    order = [next(i for i, name in names.items() if name == label) for label in CLASSES]
    signature = dict(weights=digest(Path(model.ckpt_path)), size=size, classes=CLASSES,
                     device=str(device), ultralytics=version('ultralytics')) if cache is not None else None
    scores = np.empty((len(images), len(CLASSES)), dtype=float)
    for start in range(0, len(images), batch_size):
        missing = []
        for index in range(start, min(start + batch_size, len(images))):
            image = images[index]
            path = None
            if cache is not None:
                if isinstance(image, (str, Path)):
                    fingerprint = digest(Path(image))
                else:
                    pixels = np.asarray(image)
                    fingerprint = hashlib.sha256(pixels.tobytes() + str((type(image).__name__, pixels.shape, pixels.dtype.str)).encode()).hexdigest()
                key = hashlib.sha256(json.dumps(dict(signature, image=fingerprint), sort_keys=True).encode()).hexdigest()
                path = Path(cache) / f'{key}.json'
            if path is not None and path.is_file():
                scores[index] = json.loads(path.read_text())
            else:
                missing.append((index, image, path))
        if missing:
            results = model.predict([str(row[1]) if isinstance(row[1], Path) else row[1] for row in missing],
                                    imgsz=size, device=device, verbose=False, save=False)
            for (index, _, path), result in zip(missing, results):
                scores[index] = result.probs.data.cpu().numpy()[order]
                if path is not None:
                    atomic_write(path, json.dumps(scores[index].tolist()))
    return scores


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


def classifier_experiment(export, experiment, variants, mode, source, parameters, *, parent=None, parent_export=None):
    """Sprawdź pochodzenie trzyklasowego eksportu i zachowaj kartę czytaną przez notebook oceny."""
    export, experiment = Path(export), Path(experiment)
    manifest_path = export / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    recordings = manifest.get('recording_metadata') or read_registry()
    if manifest.get('purpose') == 'evaluation':
        raise ValueError('Wybrany zbiór służy wyłącznie do oceny.')
    verify_export(export, manifest, variants, recordings)
    lineage, weights = [], {}
    if mode == 'finetune':
        previous = json.loads((parent / 'experiment.json').read_text(encoding='utf-8'))
        previous_path = settings.ROOT / (parent_export or previous['dataset']) / 'manifest.json'
        if digest(previous_path) != previous['manifest_sha256']:
            raise ValueError('Zmieniony manifest wcześniejszego treningu.')
        prior = json.loads(previous_path.read_text(encoding='utf-8'))
        lineage = [*previous.get('lineage', []), dict(split=prior['split'], recording_metadata=prior.get('recording_metadata') or recordings)]
        from .datasets import pen_key
        for ancestor in lineage:
            for part in ('val', 'test'):
                used = ancestor['split']['train'] + (ancestor['split']['val'] if part == 'test' else [])
                pens = {pen_key(i, ancestor['recording_metadata']) for i in used}
                if any(i in used or pen_key(i, recordings) in pens for i in manifest['split'][part]):
                    raise ValueError(f'Wcześniejszy model widział dane obecnej części {part}.')
        weights = {v: digest(parent / v / 'weights/best.pt') for v in variants}
    checksum = digest(manifest_path)
    card = dict(dataset=export.relative_to(settings.ROOT).as_posix(), manifest_sha256=checksum, model=source,
                parameters=parameters, mode=mode, lineage=lineage, parent_weights_sha256=weights,
                parent=parent.relative_to(settings.ROOT).as_posix() if mode == 'finetune' else None)
    experiment.mkdir(parents=True, exist_ok=True)
    path = experiment / 'experiment.json'
    if mode == 'resume':
        if json.loads(path.read_text(encoding='utf-8'))['manifest_sha256'] != checksum:
            raise ValueError('Wznowienie wymaga tego samego zbioru.')
    else:
        write_new(path, json.dumps(card, indent=2).encode())
    return manifest


class EatingDataset:
    def __init__(self, manifest, *, size=224, variant='pig_only', mark_target=False,
                 classes='binary', train_ids=None, previous=None):
        self.manifest = Path(manifest)
        self.name = self.manifest.parent.name
        self.version = None if self.manifest.is_relative_to(settings.DATA / 'datasets') else self.manifest.stem
        self.task = 'eating'
        self.options = dict(size=size, variant=variant, mark_target=mark_target, classes=classes, train_ids=train_ids)
        self.previous = previous
        self.cases = classification_cases(self.manifest, classes)
        if train_ids is not None:
            self.cases = self.cases[(self.cases.split != 'train') | self.cases.case_id.isin(train_ids)]
        self._checksum = digest(self.manifest)
        self._input = None

    def _prepare(self):
        if digest(self.manifest) != self._checksum:
            raise ValueError(f'Zmieniony manifest: {self.manifest}')
        if self._input is None:
            self._input = prepare_input(self.manifest, **self.options, previous=self.previous)
        return self._input

    @property
    def directory(self):
        return self._prepare()[0]

    @property
    def identity(self):
        return self._prepare()[1]

    def get_labels(self, split):
        return self.cases[self.cases.split == split].label.tolist()

    def get_images(self, split):
        rows = self.cases[self.cases.split == split]
        return [self.directory / split / (str(row.target) if self.options['classes'] == 'binary' else row.label)
                / (row.case_id + '.png') for row in rows.itertuples()]

    def statistics(self):
        from .datasets import _statistics
        frozen = json.loads(self.manifest.read_text(encoding='utf-8'))
        pens = frozen.get('pens')
        if pens is None:
            from .datasets import pen_key
            records = frozen.get('recording_metadata') or read_registry()
            pens = {i: pen_key(i, records) for i in self.cases.recording_id.unique()}
        rows = {}
        for part in ('train', 'val', 'test', 'total'):
            frame = self.cases if part == 'total' else self.cases[self.cases.split == part]
            ids = sorted(frame.recording_id.unique())
            rows[part] = dict(recordings=len(ids), pens=len({tuple(pens[i]) for i in ids}), images=len(frame),
                              objects=len(frame), recording_ids=ids, classes=frame.label.value_counts().to_dict())
        return _statistics(rows)

    def info(self):
        from .datasets import display_table
        return display_table(self.statistics())


class ExportedEatingDataset(EatingDataset):
    """Odczyt istniejących eksportów klasyfikacyjnych, także sprzed freeze_cases."""

    def __init__(self, path, variant=None):
        self.manifest = Path(path)
        frozen = json.loads(self.manifest.read_text(encoding='utf-8'))
        self.name = self.manifest.parent.name
        self.task = 'eating'
        self.version = frozen.get('dataset_version', frozen.get('source_version'))
        self._checksum = digest(self.manifest)
        self.variant = variant or ('pig_only' if 'cases' in frozen else next(iter(frozen['margins'])))
        if self.variant not in (VARIANTS if 'cases' in frozen else frozen['margins']):
            raise ValueError(f'Nieznany wariant: {self.variant}')
        self._folder = self.manifest.parent / self.variant
        self._frozen = frozen
        if 'cases' in frozen:
            self.cases = pd.DataFrame(frozen['cases'])
            self._paths = [self._folder / row.split / row.label / row.file for row in self.cases.itertuples()]
        else:
            self.cases = pd.DataFrame(frozen['samples']).rename(columns={'part': 'split', 'label': 'target'})
            self.cases['case_id'] = self.cases.frame_id + '_P' + self.cases.pig_id.astype(str)
            self.cases['label'] = self.cases.target.map({0: 'not_eating', 1: 'eating'})
            self._paths = [self._folder / row.file for row in self.cases.itertuples()]

    @property
    def directory(self):
        if digest(self.manifest) != self._checksum:
            raise ValueError('Zmieniony manifest eksportu.')
        if 'cases' in self._frozen:
            verify_export(self.manifest.parent, self._frozen, [self.variant],
                          self._frozen.get('recording_metadata') or read_registry())
        else:
            for path, row in zip(self._paths, self.cases.itertuples(), strict=True):
                if row.recording_id not in self._frozen['split'][row.split] or digest(path) != row.crop_sha256[self.variant]:
                    raise ValueError(f'Niezgodna próbka: {path}')
        from .datasets import prepared_name
        from .io import write_json
        destination = self._folder.resolve() if self._folder.resolve().is_relative_to(settings.DATA / 'datasets') else settings.DATA / 'datasets/jedzenie/eksporty' / self.name / self.variant
        destination.mkdir(parents=True, exist_ok=True)
        for path in self._paths:
            target = destination / path.relative_to(self._folder)
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(path, target)
                except OSError:
                    import shutil
                    shutil.copyfile(path, target)
            if digest(target) != digest(path):
                raise ValueError(f'Zmieniony wycinek: {target}')
        write_new(destination / 'identity.json', json.dumps(self.identity, sort_keys=True).encode())
        return destination

    @property
    def identity(self):
        frozen = self._frozen
        info = dict(task='eating', dataset_name=self.name, dataset_version=self.version, dataset_sha256=self._checksum,
                    export_path=(self.manifest.parent.relative_to(settings.ROOT).as_posix() if self.manifest.is_relative_to(settings.DATA)
                                 else self.manifest.parent.relative_to(settings.ROOT / 'results').as_posix()),
                    variant=self.variant, purpose=frozen.get('purpose', 'training'), split=frozen['split'],
                    counts=self.cases.split.value_counts().to_dict())
        if frozen.get('frozen'):
            info.update(frozen=frozen['frozen'], frozen_sha256=frozen['frozen_sha256'], size=frozen['size'])
        return info

    def get_images(self, split):
        folder = self.directory
        return [folder / p.relative_to(self._folder)
                for p, part in zip(self._paths, self.cases.split, strict=True) if part == split]


def subset_cases(dataset, destination, *, train=None, val=None, test=None, train_fraction=1, seed=42):
    """Zamroź zatwierdzone przypadki z wybranych nagrań, zachowując przypisanie kojców."""
    from .datasets import sample_training_pens, validate_split
    frozen = json.loads(dataset.manifest.read_text(encoding='utf-8'))
    split = frozen['split']
    if any(ids is not None for ids in (train, val, test)):
        if train_fraction != 1:
            raise ValueError('Wybierz ręczny podział albo train_fraction.')
        selection = {part: list(ids or []) for part, ids in zip(('train', 'val', 'test'), (train, val, test))}
        if any(set(ids) - set(split[part]) for part, ids in selection.items()):
            raise ValueError('Przeniesienie nagrań między zamrożonymi częściami wymaga osobnego protokołu.')
    else:
        selection = dict(split, train=sample_training_pens(split['train'], frozen['pens'], train_fraction, seed))
    records = {i: dict(zip(('farm', 'building', 'pen'), pen)) for i, pen in frozen['pens'].items()}
    purpose = 'training' if selection['train'] else 'evaluation'
    validate_split(selection, records, purpose=purpose)
    ids = {i for group in selection.values() for i in group}
    allowed = set(dataset.cases.case_id)
    cases = [row for row in frozen['cases'] if row['recording_id'] in ids and row['case_id'] in allowed]
    derived = dict(frozen, split=selection, cases=cases, purpose=purpose, pens={i: frozen['pens'][i] for i in ids},
                   parent_manifest=dataset.manifest.relative_to(settings.ROOT).as_posix(),
                   parent_sha256=digest(dataset.manifest))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / destination.name
        content = json.dumps(derived, ensure_ascii=False, indent=2).encode()
        stage.write_bytes(content)
        classification_cases(stage, dataset.options['classes'])
        write_new(destination, content)
    return destination
