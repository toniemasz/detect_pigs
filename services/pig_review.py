"""Propozycje YOLO, decyzje użytkownika i import zweryfikowanej klatki."""
from dataclasses import dataclass, replace
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from filelock import FileLock
from PIL import Image

from configs import settings
from .annotations import LocalReview, import_annotations, label_content, txt_content, validate_box
from .datasets import approved_labels
from .frames import verify_extraction
from .errors import BatchOperationError
from .io import atomic_write, digest, write_new


MIN_CONFIDENCE = 0.01


def unannotated_frames(recording_id):
    """Klatki w kolejności ekstrakcji, bez ramek świń i bez potwierdzonego braku świń."""
    _, rows = verify_extraction(recording_id, verify_images=False)
    frames = {}
    for image, _, row in rows:
        label = image.parent / 'labels' / image.with_suffix('.txt').name
        if row.get('reviewed_negative') is True or (label.is_file() and label.read_bytes().strip()):
            continue
        frames[image] = row['image_sha256']
    return frames


def read_photo(path, expected_hash):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected_hash:
        raise ValueError(f'{path.name}: zdjęcie różni się od zatwierdzonej ekstrakcji.')
    with Image.open(BytesIO(raw)) as image:
        return image.convert('RGB')


@dataclass(frozen=True)
class Box:
    xywh: tuple
    score: float | None = None
    accepted: bool = False


def duplicates(xywh, others):
    """Próg IoU 0,98 usuwa praktycznie identyczne ramki, także po zaokrągleniu TXT."""
    from ultralytics.utils.metrics import bbox_ioa
    from ultralytics.utils.ops import xywh2xyxy

    if not others:
        return False
    candidate = xywh2xyxy(np.array([xywh], dtype=float))
    existing = xywh2xyxy(np.array(others, dtype=float))
    return bool((bbox_ioa(candidate, existing, iou=True, eps=1e-15) >= .98).any())


class PigReview:
    def __init__(self, image, image_hash, model, photo, *, proposals=None):
        self.image = image
        self.image_hash = image_hash
        self.label = image.parent / 'labels' / image.with_suffix('.txt').name
        self.previous = self.label.read_bytes() if self.label.exists() else None
        self.boxes = []
        if self.previous is not None:
            existing = txt_content(self.previous.decode('utf-8-sig'), self.label)
            version = (image.stem, image_hash, sha256(existing.encode()).hexdigest())
            approved = bool(existing) and version in approved_labels()
            for line in dict.fromkeys(existing.splitlines()):
                self.boxes.append(Box(tuple(map(float, line.split()[1:])), accepted=approved))

        # Raz na zdjęcie. Zmiana progu filtruje te same propozycje i zachowuje decyzje.
        if proposals is None:
            result = model.predict(photo, conf=MIN_CONFIDENCE, classes=[0], save=False, verbose=False)[0]
            proposals = [dict(xywh=coords, score=score)
                         for coords, score in zip(result.boxes.xywhn.tolist(), result.boxes.conf.tolist())]
        stored = [box.xywh for box in self.boxes]
        for proposal in proposals:
            coords, score = proposal['xywh'], proposal['score']
            if not duplicates(coords, stored):
                self.boxes.append(Box(tuple(coords), score))
                stored.append(coords)
        self.history = []
        self.checkpoint = self.boxes.copy()
        self.report = None

    def visible(self, confidence):
        return [i for i, box in enumerate(self.boxes)
                if box.accepted or box.score is None or box.score >= confidence]

    def change(self, index, box):
        if box is not None:
            validate_box([0, *box.xywh], 0, self.image.name)
            others = [b.xywh for i, b in enumerate(self.boxes) if i != index and b.accepted]
            if duplicates(box.xywh, others):
                raise ValueError('Ta świnia ma już niemal identyczną zatwierdzoną ramkę.')
        self.history.append(self.boxes.copy())
        if index is None:
            self.boxes.append(box)
        elif box is None:
            del self.boxes[index]
        else:
            self.boxes[index] = box

    def accept(self, index):
        if not self.boxes[index].accepted:
            self.change(index, replace(self.boxes[index], accepted=True))

    def undo(self):
        if self.history:
            self.boxes = self.history.pop()

    def reviewed_content(self, confidence):
        if any(not self.boxes[i].accepted for i in self.visible(confidence)):
            raise ValueError('Najpierw zaakceptuj lub odrzuć każdą widoczną propozycję.')
        return label_content([[0, *b.xywh] for b in self.boxes if b.accepted], self.image.name)

    def needs_replacement(self, content):
        return (self.previous is not None
                and txt_content(self.previous.decode('utf-8-sig'), self.label) != content)

    def save(self, confidence, *, replace_existing=False, confirm_empty=False):
        content = self.reviewed_content(confidence)
        if not content and not confirm_empty:
            raise ValueError('Potwierdź, że na zdjęciu nie ma świń.')
        replacing = self.needs_replacement(content)
        if replacing and not replace_existing:
            raise ValueError('Zmiana istniejących etykiet wymaga potwierdzenia.')
        review = LocalReview(self.image, self.image_hash,
                             sha256(self.previous).hexdigest() if replacing else None, confirm_empty)
        header = {'type': 'dataset', 'task': 'detect', 'class_names': ['pig']}
        item = {'type': 'image', 'file': self.image.name, 'annotations': {
            'boxes': [[0, *b.xywh] for b in self.boxes if b.accepted]},
            'metadata': {'reviewed': True, 'reviewed_negative': not content,
                         'image_sha256': self.image_hash}}
        raw = (json.dumps(header) + '\n' + json.dumps(item) + '\n').encode()
        source = settings.DATA / 'imports' / 'model_review' / (sha256(raw).hexdigest() + '.ndjson')
        source.parent.mkdir(parents=True, exist_ok=True)
        write_new(source, raw)

        warning = None
        with FileLock(self.image.parent / '.pig_review.lock', timeout=3):
            current = self.label.read_bytes() if self.label.exists() else None
            if current != self.previous and (current is None or
                    txt_content(current.decode('utf-8-sig'), self.label) != content):
                raise ValueError(f'{self.label.name}: etykiety zmieniły się od otwarcia zdjęcia.')
            try:
                report = import_annotations(source, confirmed=True, local_review=review)
            except BatchOperationError as exc:
                # Import kontroluje również inne etykiety tego nagrania.
                if not exc.report['approvals']:
                    raise
                report = exc.report
                warning = str(exc)
            self.previous = self.label.read_bytes()
        self.report = report['report_path']
        self.checkpoint = self.boxes.copy()
        return warning


def scan_missing_pigs(dataset_name, dataset_version, cv_name, output, *, confidence=.5,
                      device='mps', test_run=None, group=None):
    """Kolejka brakujących ramek: train/val z modeli CV, test z osobnego modelu."""
    import yaml
    from ultralytics.utils.metrics import bbox_ioa
    from ultralytics.utils.ops import xywh2xyxy
    from .datasets import (TRAINING_DIR, check_evaluation_overlap, cross_validation_splits,
                           load_dataset, verify_dataset)
    from .video import load_pig_model
    from .ml import _run

    output = Path(output)
    if output.exists():
        raise FileExistsError(f'{output}: otwórz istniejącą kolejkę albo wybierz nową nazwę.')
    if not MIN_CONFIDENCE <= confidence <= 1:
        raise ValueError('Próg pewności musi mieścić się w zakresie 0.01–1.')
    dataset = load_dataset(dataset_name, dataset_version)
    jobs, missing = [], []
    for fold, split in cross_validation_splits(dataset_name, dataset_version).items():
        name = f'{cv_name}_fold_{fold:02d}'
        run = _run(name, 'pig', group)
        legacy = TRAINING_DIR / name
        if group is not None and not run.exists() and legacy.is_dir():
            run = legacy
        if not (run / 'weights/best.pt').is_file():
            missing.append(run.name)
            continue
        data = verify_dataset(run)
        snapshot = yaml.safe_load((data.parent / 'experiment.yaml').read_text())
        if (snapshot['recordings'] != split or snapshot.get('dataset_name') != dataset_name
                or snapshot.get('dataset_version') != dataset_version):
            raise ValueError(f'{run.name}: model nie pochodzi z wybranego podziału CV.')
        jobs.append((run, split['val']))
    if missing:
        raise ValueError('Najpierw wykonaj brakujące treningi w pipelines/detekcja_swin/05_pig_train.ipynb '
                         f'(NAME={cv_name!r}, DATASET_NAME={dataset_name!r}, '
                         f'DATASET_VERSION={dataset_version}): ' + ', '.join(missing))
    if test_run is not None:
        test_run = Path(test_run)
        check_evaluation_overlap(test_run, dataset_name, dataset_version, 'test')
        if not (test_run / 'weights/best.pt').is_file():
            raise FileNotFoundError(test_run / 'weights/best.pt')
        jobs.append((test_run, dataset['recordings']['test']))

    queue = dict(dataset_name=dataset_name, dataset_version=dataset_version,
                 confidence=confidence, match_iou=.5, scanned=0, entries=[])
    for run, ids in jobs:
        weights = run / 'weights/best.pt'
        model = load_pig_model(weights)
        model_hash = digest(weights)
        for ident in ids:
            print(f'{run.name}: {ident}', flush=True)
            for sample in dataset['samples'][ident]:
                image = settings.ROOT / sample['image']
                photo = read_photo(image, sample['image_sha256'])
                label = image.parent / 'labels' / image.with_suffix('.txt').name
                raw = label.read_bytes()
                content = txt_content(raw.decode('utf-8-sig'), label)
                annotated = [list(map(float, line.split()[1:])) for line in content.splitlines()]
                result = model.predict(photo, conf=confidence, device=device,
                                       classes=[0], save=False, verbose=False)[0]
                boxes = result.boxes.xywhn.cpu().numpy()
                if annotated and len(boxes):
                    overlaps = bbox_ioa(xywh2xyxy(boxes),
                                        xywh2xyxy(np.array(annotated)), iou=True)
                    unmatched = overlaps.max(axis=1) < .5
                else:
                    unmatched = np.ones(len(boxes), dtype=bool)
                proposals = [dict(xywh=coords.tolist(), score=float(score))
                             for coords, score, keep in zip(boxes, result.boxes.conf.tolist(), unmatched)
                             if keep]
                queue['scanned'] += 1
                if proposals:
                    queue['entries'].append(dict(
                        image=sample['image'], image_sha256=sample['image_sha256'],
                        label_sha256=sha256(raw).hexdigest(), recording=ident,
                        model=str(weights.relative_to(settings.ROOT)), model_sha256=model_hash,
                        proposals=proposals, status='pending'))
        del model
    queue['entries'].sort(key=lambda row: -max(p['score'] for p in row['proposals']))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_new(output, (json.dumps(queue, ensure_ascii=False, indent=2) + '\n').encode())
    print(f"Do przeglądu: {len(queue['entries'])} / {queue['scanned']} zdjęć. Kolejka: {output}")
    return output


def mark_reviewed(queue_path, image, label):
    """Zapis postępu po zatwierdzeniu pełnego zestawu ramek zdjęcia."""
    with FileLock(str(queue_path) + '.lock', timeout=3):
        queue = json.loads(queue_path.read_text())
        entry = next(row for row in queue['entries'] if settings.ROOT / row['image'] == image)
        entry['status'] = 'reviewed'
        entry['reviewed_label_sha256'] = digest(label)
        atomic_write(queue_path, json.dumps(queue, ensure_ascii=False, indent=2) + '\n')
