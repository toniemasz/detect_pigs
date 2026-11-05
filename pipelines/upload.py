"""Paczka JPG do ręcznego wysłania; metadane pozostają lokalnie."""
import json
import re
import shutil
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from uuid import uuid4
from configs import settings
from .common import atomic_write, digest
from .metadata import canonical_id
from .video import verify_extraction


def exported_extractions(recording_ids):
    """Gotowe paczki bieżącej wersji ekstrakcji; manifesty są rejestrem eksportów."""
    from .video import extraction_folder
    exported = {ident: [] for ident in recording_ids}
    current = {}
    for ident in exported:
        plan = extraction_folder(ident) / 'extraction.json'
        if plan.is_file():
            current[ident] = json.loads(plan.read_text(encoding='utf-8'))
    for manifest_path in sorted((settings.DATA / 'exports').glob('*/manifest.json')):
        folder = manifest_path.parent
        if folder.name.startswith('.') or not (folder / 'images.zip').is_file():
            continue
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        for ident in exported.keys() & set(manifest['recording_ids']):
            snapshot = folder / 'metadata' / (ident + '_extraction.json')
            if (ident in current and snapshot.is_file()
                    and json.loads(snapshot.read_text(encoding='utf-8')) == current[ident]):
                exported[ident].append(folder.resolve())
    return exported


def run_export(*, mode, recording_ids, name=None):
    from .metadata import read_registry
    from .video import extraction_folder, read_extraction
    records = read_registry()
    if mode == 'selected':
        selected = list(dict.fromkeys(canonical_id(ident) for ident in recording_ids))
        unknown = [ident for ident in selected if ident not in records]
        if unknown:
            raise ValueError(f'Nieznane nagrania: {", ".join(unknown)}')
    elif mode in ('all', 'pending'):
        selected = [ident for ident in records
                    if (extraction_folder(ident) / 'extraction.json').is_file()
                    and read_extraction(ident)['complete']]
        if mode == 'pending':
            exported = exported_extractions(selected)
            selected = [ident for ident in selected if not exported[ident]]
    else:
        raise ValueError("MODE musi być 'selected', 'all' albo 'pending'")
    if not selected:
        print('Brak nagrań do eksportu.')
        return None
    if name is None:
        name = datetime.now().astimezone().strftime('export_%Y%m%d_%H%M%S_%f')
    destination = export_upload(name, selected)
    print(f'Wyeksportowano {", ".join(selected)}: {destination / "images.zip"}')
    return destination


def export_upload(name, recording_ids):
    if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', name):
        raise ValueError('Nazwa paczki: litery, cyfry, myślniki, podkreślenia')
    ids = [canonical_id(value) for value in recording_ids]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('Wybierz nagrania bez powtórzeń')
    destination = settings.DATA / 'exports' / name
    if destination.exists():
        raise FileExistsError(f'Paczka już istnieje: {destination}')
    prepared = [verify_extraction(ident) for ident in ids]
    if not all(rows for _, rows in prepared):
        raise ValueError('Pusta ekstrakcja')
    temporary = destination.with_name('.' + name + '_' + uuid4().hex)
    temporary.mkdir(parents=True)
    try:
        metadata = temporary / 'metadata'
        metadata.mkdir()
        frames = {}
        hashes = defaultdict(list)
        with zipfile.ZipFile(temporary / 'images.zip', 'w', compression=zipfile.ZIP_STORED) as archive:
            for plan, rows in prepared:
                ident = plan['recording_id']
                atomic_write(metadata / (ident + '_extraction.json'), json.dumps(plan, ensure_ascii=False, indent=2) + '\n')
                for image, sidecar, row in rows:
                    if image.name in frames:
                        raise ValueError('Powtórzona nazwa zdjęcia')
                    content = image.read_bytes()
                    import hashlib
                    if hashlib.sha256(content).hexdigest() != row['image_sha256']:
                        raise ValueError(f'JPG zmienił się podczas eksportu: {image}')
                    # W archiwum są tylko surowe JPG, bez pustych/fikcyjnych etykiet.
                    archive.writestr(image.name, content)
                    atomic_write(metadata / sidecar.name, json.dumps(row, ensure_ascii=False, indent=2) + '\n')
                    frames[image.name] = row
                    hashes[row['image_sha256']].append(row['frame_id'])
        manifest = {'schema_version': 1, 'created_at': datetime.now(timezone.utc).isoformat(),
                    'export_path': str(destination.resolve()),
                    'recording_ids': ids, 'images_zip_sha256': digest(temporary / 'images.zip'),
                    'frame_count': len(frames), 'frames': frames,
                    'identical_image_groups': [v for v in hashes.values() if len(v) > 1],
                    'note': 'Keep locally. Platform may re-encode images; original SHA256 may not match downloaded JPG. Never guess renamed or ambiguous mappings.'}
        atomic_write(temporary / 'manifest.json', json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary.rename(destination)
        return destination
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
