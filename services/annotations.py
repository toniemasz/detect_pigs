"""Wymiana zdjęć i ręcznie zatwierdzonych anotacji z platformą Ultralytics."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path, PurePosixPath
import re
from zipfile import ZipFile
import hashlib

from configs import settings
from .frames import verify_extraction
from .exports import export_manifests
from .errors import BatchOperationError
from .io import atomic_write, digest, write_new
from .recordings import read_registry
from services.huggingface import auto_sync

# Tolerancja drobnych różnic na krawędzi w eksporcie; bez przycinania ramek.
BOUNDARY_TOLERANCE = 5e-5


@dataclass(frozen=True)
class Annotation:
    source: str
    content: str = ''
    error: str | None = None


@dataclass(frozen=True)
class LocalReview:
    image: Path
    image_sha256: str
    replace_sha256: str | None = None  # Wersja TXT, na której zastąpienie wyraził zgodę użytkownik.
    negative_confirmed: bool = False


def class_mapping(data):
    if not isinstance(data, dict):
        raise ValueError('Opis klas musi być obiektem z names lub class_names.')
    names = data.get('class_names', data.get('names'))
    if isinstance(names, list):
        names = dict(enumerate(names))
    if isinstance(names, dict) and len(names) == 1:
        key, value = next(iter(names.items()))
        if key in (0, '0') and isinstance(value, str) and value.strip().casefold() == 'pig':
            return 0
    raise ValueError(f'Wymagana jest dokładnie jedna klasa: 0: pig. Otrzymano: {names!r}')


def validate_box(box, pig_id, where):
    if not isinstance(box, (list, tuple)) or len(box) != 5:
        raise ValueError(f'{where}: oczekiwano [class, cx, cy, w, h].')
    if any(isinstance(value, bool) for value in box):
        raise ValueError(f'{where}: wartości logiczne nie są współrzędnymi.')
    try:
        values = [float(value) for value in box]
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f'{where}: nieprawidłowe wartości ramki.') from None
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f'{where}: NaN lub inf w ramce.')
    cls, x, y, w, h = values
    if cls != pig_id or cls != 0:
        raise ValueError(f'{where}: dozwolona jest wyłącznie klasa 0: pig.')
    if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
        raise ValueError(f'{where}: współrzędne spoza zakresu 0–1.')
    tolerance = BOUNDARY_TOLERANCE
    if (x - w / 2 < -tolerance or x + w / 2 > 1 + tolerance
            or y - h / 2 < -tolerance or y + h / 2 > 1 + tolerance):
        raise ValueError(f'{where}: ramka wychodzi poza obraz.')
    return f'0 {x:.17g} {y:.17g} {w:.17g} {h:.17g}'


def label_content(boxes, where):
    if not isinstance(boxes, list):
        raise ValueError(f'{where}: boxes musi być listą.')
    lines = [validate_box(box, 0, where) for box in boxes]
    return ''.join(line + '\n' for line in sorted(lines))


def txt_content(text, where):
    return label_content([line.split() for line in text.splitlines() if line.strip()], where)


def annotation_status(image, metadata):
    """Wspólny status lokalnych oznaczeń świń dla podglądu i eksportu."""
    label = image.parent / 'labels' / (image.stem + '.txt')
    content = txt_content(label.read_text(encoding='utf-8-sig'), label) if label.is_file() else ''
    if metadata.get('reviewed_negative') is True:
        if not label.is_file() or content:
            raise ValueError(f'{image.name}: potwierdzony brak świń wymaga pustej etykiety TXT.')
        return 'Oznaczone', 'Potwierdzono brak świń'
    if content:
        return 'Oznaczone', f'Ramki świń: {len(content.splitlines())}'
    return 'Do oznaczenia', 'Brak oznaczeń świń'


def parse_ndjson(path):
    header = False
    with path.open(encoding='utf-8-sig') as stream:
        for number, raw in enumerate(stream, 1):
            if not raw.strip():
                continue
            row = json.loads(raw)
            if not isinstance(row, dict):
                raise ValueError(f'Wiersz {number}: oczekiwano obiektu JSON.')
            if row.get('type') == 'dataset':
                if header or row.get('task') != 'detect':
                    raise ValueError('Wymagany pojedynczy nagłówek dataset z task=detect.')
                class_mapping(row)
                header = True
                continue
            if row.get('type') != 'image':
                raise ValueError(f'Wiersz {number}: nieobsługiwany typ rekordu.')
            if not header:
                raise ValueError('Brak nagłówka dataset przed zdjęciami.')
            name = row.get('file')
            try:
                annotations = row.get('annotations')
                if annotations is None:
                    annotations = {}
                if not isinstance(annotations, dict):
                    raise ValueError('Błędne annotations.')
                if any(value for key, value in annotations.items() if key != 'boxes'):
                    raise ValueError('Obsługiwane są wyłącznie ramki detection.')
                metadata = row.get('metadata', {})
                if metadata is None:
                    metadata = {}
                if not isinstance(metadata, dict):
                    raise ValueError('Błędne metadata.')
                if metadata.get('reviewed') is False:
                    raise ValueError('Obraz jawnie niezatwierdzony (reviewed=false).')
                yield Annotation(name, label_content(annotations.get('boxes', []), name))
            except ValueError as exc:
                yield Annotation(name, error=f'Wiersz {number}: {exc}')
    if not header:
        raise ValueError('Brak nagłówka dataset.')


def parse_zip(path):
    import yaml
    with ZipFile(path) as archive:
        members = archive.namelist()
        if len(set(members)) != len(members):
            raise ValueError('ZIP zawiera powtórzone ścieżki.')
        configs = [name for name in members if PurePosixPath(name).name.lower() in
                   ('data.yaml', 'dataset.yaml', 'data.yml', 'dataset.yml')]
        classes = [name for name in members if PurePosixPath(name).name == 'classes.txt']
        if configs:
            chosen = min(configs, key=lambda name: (len(PurePosixPath(name).parts), name))
            class_mapping(yaml.safe_load(archive.read(chosen)) or {})
        elif len(classes) == 1:
            class_mapping({'names': archive.read(classes[0]).decode('utf-8-sig').splitlines()})
        else:
            raise ValueError('ZIP wymaga data.yaml lub classes.txt z klasą 0: pig.')
        labels = [name for name in members if name.lower().endswith('.txt')
                  and 'labels' in PurePosixPath(name).parts]
        label_keys = {PurePosixPath(name).stem for name in labels}
        for name in labels:
            try:
                yield Annotation(name, txt_content(archive.read(name).decode('utf-8-sig'), name))
            except (ValueError, UnicodeError) as exc:
                yield Annotation(name, error=str(exc))
        # Zdjęcia bez odpowiadającego TXT również wchodzą do raportu braków.
        for name in members:
            if (PurePosixPath(name).suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp'}
                    and PurePosixPath(name).stem not in label_keys):
                yield Annotation(name)


def match_frame(name, records, manifests, verified):
    if not isinstance(name, str):
        raise ValueError('Brak nazwy zdjęcia.')
    path = PurePosixPath(name.replace('\\', '/'))
    if path.is_absolute() or '..' in path.parts:
        raise ValueError('Niebezpieczna ścieżka.')
    match = re.fullmatch(r'(rec_[0-9]{4,})_F([0-9]{8,})', path.stem)
    if not match or path.suffix.lower() not in ('.jpg', '.txt'):
        raise ValueError('Nieznana lub zmieniona nazwa klatki; nie zgaduję dopasowania.')
    ident = match[1]
    if ident not in records:
        raise ValueError(f'Brak nagrania {ident} w recordings.json.')
    if any(re.fullmatch(r'rec_[0-9]{4,}', part) and part != ident for part in path.parts[:-1]):
        raise ValueError('ID katalogu i klatki są sprzeczne.')
    if ident not in verified:
        _, rows = verify_extraction(ident)
        verified[ident] = {row['frame_id']: (image, row) for image, _, row in rows}
    if path.stem not in verified[ident]:
        raise ValueError('Klatka nie istnieje w bieżącej ekstrakcji.')
    image, row = verified[ident][path.stem]
    if row not in manifests.get(image.name, []):
        raise ValueError('Brak zgodnego lokalnego manifestu eksportu (lub zmieniona ekstrakcja).')
    return ident, image


def import_annotations(source, *, confirmed=False, local_review=None):
    """confirmed=True oznacza świadome potwierdzenie ręcznej weryfikacji eksportu."""
    if confirmed is not True:
        raise ValueError('Import wymaga potwierdzenia ręcznej weryfikacji anotacji (confirmed=True).')
    source = Path(source).expanduser().resolve()
    if source.suffix.lower() not in ('.ndjson', '.zip'):
        raise ValueError('Wybierz plik .ndjson albo .zip.')
    source_hash = digest(source)
    items = list((parse_ndjson if source.suffix.lower() == '.ndjson' else parse_zip)(source))
    records = read_registry()
    verified, groups = {}, defaultdict(list)
    if local_review is None:
        manifests = defaultdict(list)
        for _, manifest in export_manifests():
            for name, row in manifest['frames'].items():
                manifests[name].append(row)
    else:
        # Dla lokalnego oryginału potwierdzeniem tożsamości jest bieżąca ekstrakcja i SHA zdjęcia z edytora.
        image = local_review.image
        if len(items) != 1 or items[0].source != image.name:
            raise ValueError('Zapis z edytora musi dotyczyć dokładnie jednego wybranego zdjęcia.')
        ident = image.parent.name
        if ident not in records:
            raise ValueError(f'Brak nagrania {ident} w recordings.json.')
        _, rows = verify_extraction(ident, verify_images=False)
        verified[ident] = {row['frame_id']: (path, row) for path, _, row in rows}
        entry = verified[ident].get(image.stem)
        if (not entry or entry[0] != image or entry[1]['image_sha256'] != local_review.image_sha256
                or digest(image) != local_review.image_sha256):
            raise ValueError(f'{image.name}: zdjęcie zmieniło się od rozpoczęcia weryfikacji.')
    report = {'source': str(source), 'source_sha256': source_hash,
              'confirmed_reviewed': True, 'recordings': {}, 'details': [], 'approvals': []}

    def detail(status, item, reason, ident=None, **counts):
        report['details'].append({'status': status, 'source': item.source,
                                  'recording_id': ident, 'reason': reason, **counts})

    for item in items:
        if local_review is None:
            try:
                ident, image = match_frame(item.source, records, manifests, verified)
            except (ValueError, OSError, KeyError) as exc:
                detail('unmatched', item, str(exc))
                continue
        stats = report['recordings'].setdefault(ident, Counter())
        if item.error:
            stats['invalid'] += 1
            detail('invalid', item, item.error, ident)
        elif not item.content and not (local_review and local_review.negative_confirmed):
            stats['unannotated'] += 1
        else:
            groups[(ident, image)].append(item)

    for (ident, image), incoming in groups.items():
        stats = report['recordings'][ident]
        label = image.parent / 'labels' / image.with_suffix('.txt').name
        existing = None
        old_count = None
        if label.exists():
            try:
                existing = txt_content(label.read_text(encoding='utf-8-sig'), label)
                old_count = len(existing.splitlines())
            except (ValueError, UnicodeError) as exc:
                stats['conflicts'] += len(incoming)
                for item in incoming:
                    detail('conflict', item, f'Niepoprawna istniejąca etykieta: {exc}', ident,
                           existing_boxes=old_count, imported_boxes=len(item.content.splitlines()))
                continue
        versions = {item.content for item in incoming}
        for item in incoming:
            count = len(item.content.splitlines())
            row = verified[ident][image.stem][1]
            if (local_review and local_review.replace_sha256 and existing != item.content
                    and label.is_file() and digest(label) == local_review.replace_sha256):
                atomic_write(label, item.content)
                stats['replaced'] += 1
                detail('replaced', item, 'Zastąpiono po potwierdzeniu w edytorze.', ident,
                       previous_sha256=local_review.replace_sha256, existing_boxes=old_count,
                       imported_boxes=count)
                existing = item.content
            elif (local_review is None and len(versions) == 1 and existing == '' and item.content
                  and row.get('reviewed_negative') is not True):
                atomic_write(label, item.content)
                existing, old_count = item.content, count
                stats['added'] += 1
                detail('added', item, 'Uzupełniono pustą, niezatwierdzoną etykietę.', ident,
                       imported_boxes=count)
            elif (len(versions) > 1 or (existing is not None and existing != item.content)
                  or (local_review and local_review.replace_sha256 and existing is None)):
                stats['conflicts'] += 1
                detail('conflict', item, 'Różne anotacje tej samej klatki.', ident,
                       existing_boxes=old_count, imported_boxes=count)
            elif existing is not None:
                stats['duplicates'] += 1
                detail('duplicate', item, 'Istnieje.', ident, existing_boxes=old_count)
            else:
                label.parent.mkdir(parents=True, exist_ok=True)
                write_new(label, item.content.encode('utf-8'))
                existing, old_count = item.content, count
                stats['added'] += 1
            if len(versions) == 1 and existing == item.content:
                row = verified[ident][image.stem][1]
                if local_review and (row.get('reviewed_negative') is True) != (not item.content):
                    if item.content:
                        row.pop('reviewed_negative', None)
                    else:
                        row['reviewed_negative'] = True
                    atomic_write(image.with_suffix('.json'), json.dumps(row, ensure_ascii=False, indent=2) + '\n')
                report['approvals'].append({
                    'frame_id': image.stem,
                    'image_sha256': row['image_sha256'],
                    'label_sha256': hashlib.sha256(item.content.encode('utf-8')).hexdigest(),
                })

    for ident, stats in report['recordings'].items():
        stats['total_labeled'] = stats['total_boxes'] = 0
        for image, _ in verified[ident].values():
            label = image.parent / 'labels' / image.with_suffix('.txt').name
            if not label.exists():
                continue
            try:
                content = txt_content(label.read_text(encoding='utf-8-sig'), label)
                if content:
                    stats['total_labeled'] += 1
                    stats['total_boxes'] += len(content.splitlines())
            except (ValueError, UnicodeError) as exc:
                stats['invalid_existing'] += 1
                detail('invalid_existing', Annotation(label.name), str(exc), ident)

    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    destination = settings.DATA / 'imports' / f'ultralytics_{stamp}.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    report['report_path'] = str(destination)
    write_new(destination, (json.dumps(report, ensure_ascii=False, indent=2) + '\n').encode('utf-8'))
    auto_sync()
    issues = [entry for entry in report['details'] if entry['status'] in
              ('invalid', 'unmatched', 'conflict', 'invalid_existing')]
    if issues:
        raise BatchOperationError(f'Import zakończony częściowo: {len(issues)} problemów. Raport: {destination}', report)
    return report
