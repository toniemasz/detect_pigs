"""Przypadki kontaktu z etapu 10 i wspólne dane do klasyfikacji jedzenia."""
import csv
import hashlib
import shutil
from itertools import groupby
import json
import math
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
        if case.get('image_sha256') and digest(Path(path)) != case['image_sha256']:
            raise ValueError(f'{path}: obraz zmienił się od przygotowania przypadku.')
        frame = cv2.imread(path)
        if frame is None:
            raise OSError(f'Nie można odczytać {path}')
    if case.get('frame_sha256') and hashlib.sha256(frame.tobytes()).hexdigest() != case['frame_sha256']:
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


def export_dataset(review, destination, size=224, *, dataset_name='jasne_v1', dataset_version=None, previous=None):
    if destination.exists():
        raise FileExistsError(destination)
    selected = load_dataset(dataset_name, dataset_version)
    frames = {Path(sample['image']).stem: sample for samples in selected['samples'].values() for sample in samples}
    approved = approved_cases(review)
    cases = [case for case in approved if case['frame_id'] in frames]
    print(f'Wybrano {len(cases)} z {len(approved)} zatwierdzonych przypadków według wersji zbioru.')
    split = saved_split((case['recording_id'] for case in cases),
                        dataset_name=dataset_name, dataset_version=selected['version'])
    from .datasets import leakage_warnings
    conflicts = leakage_warnings(split, selected['recording_metadata'])
    if conflicts:
        raise ValueError(conflicts[0])
    parts = {ident: part for part, ids in split.items() for ident in ids}
    for case in cases:
        if case['recording_id'] not in parts:
            raise ValueError(f"Przypisz {case['recording_id']} do części zbioru.")
        sample = frames[case['frame_id']]
        if digest(settings.ROOT / sample['image']) != sample['image_sha256']:
            raise ValueError(f"{case['frame_id']}: zmieniona klatka wybranego zbioru.")
        if not case['video'] and digest(Path(case['source'])) != sample['image_sha256']:
            raise ValueError(f"{case['frame_id']}: źródło przypadku nie jest zdjęciem z wybranej wersji zbioru.")
        if case['video']:
            from .frames import read_extraction
            from .recordings import source_signature
            plan = read_extraction(case['recording_id'])
            if (Path(case['source']).resolve() != absolute(plan['recording_snapshot']['filepath'])
                    or source_signature(Path(case['source'])) != plan['source_signature']):
                raise ValueError('Film przypadku różni się od źródła zapisanej ekstrakcji.')
        else:
            if case.get('image_sha256') and case['image_sha256'] != sample['image_sha256']:
                raise ValueError(f"{case['frame_id']}: decyzja dotyczy wcześniejszej wersji zdjęcia. Przygotuj przypadek ponownie.")
            case['image_sha256'] = sample['image_sha256']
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
        parameters = json.loads((review / 'cases.json').read_text())['parameters']
        old = json.loads((Path(previous) / 'manifest.json').read_text()) if previous else {}
        reusable = {c['crop_signature']: c for c in old.get('cases', []) if c.get('crop_signature')}
        reused = created = 0
        for _, group in groupby(cases, key=lambda c: c['frame_id']):
            group = list(group)
            frame = read_frame(group[0]) if group[0]['video'] else None
            for case in group:
                if case['video']:
                    case['frame_sha256'] = hashlib.sha256(frame.tobytes()).hexdigest()
                geometry = {k: case[k] for k in ('source', 'frame', 'video', 'pig', 'feeder')}
                geometry.update(image=case.get('image_sha256'), video_frame=case.get('frame_sha256'), size=size, format=1)
                signature = hashlib.sha256(json.dumps(geometry, sort_keys=True).encode()).hexdigest()
                case['crop_signature'] = signature
                case['crop_sha256'] = {}
                prior = reusable.get(signature)
                cached = Path(review) / 'crops' / signature
                cache_manifest = cached / 'hashes.json'
                cached_hashes = json.loads(cache_manifest.read_text()) if cache_manifest.exists() else {}
                views = None
                for variant in VARIANTS:
                    path = stage / variant / case['split'] / case['label'] / case['file']
                    if prior is not None:
                        source = Path(previous) / variant / prior['split'] / prior['label'] / prior['file']
                        if digest(source) != prior['crop_sha256'][variant]:
                            raise ValueError(f'{source}: zmieniony wcześniejszy wycinek.')
                        shutil.copyfile(source, path)
                        reused += 1
                    elif variant in cached_hashes:
                        source = cached / f'{variant}.png'
                        if digest(source) != cached_hashes[variant]:
                            raise ValueError(f'{source}: zmieniony wycinek w cache.')
                        shutil.copyfile(source, path)
                        reused += 1
                    else:
                        if frame is None:
                            frame = read_frame(case)
                        if views is None:
                            views = crops(frame, case['pig'], case['feeder'])
                        classifier_image(views[variant], size).save(path)
                        created += 1
                    case['crop_sha256'][variant] = digest(path)
                    cached.mkdir(parents=True, exist_ok=True)
                    if variant not in cached_hashes:
                        write_new(cached / f'{variant}.png', path.read_bytes())
                        cached_hashes[variant] = case['crop_sha256'][variant]
                        atomic_write(cache_manifest, json.dumps(cached_hashes))
        manifest = dict(schema_version=2, size=size, split=split, contact=parameters, cases=cases,
                        recording_metadata=selected['recording_metadata'],
                        purpose=selected['purpose'], **dataset_reference(selected))
        (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2))
        print(f'Wycinki: wykorzystano {reused}, utworzono {created}.')
        destination.mkdir()
        try:
            stage.rename(destination)
        except OSError:
            destination.rmdir()
            raise
    return destination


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
