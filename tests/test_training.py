import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from configs import settings
from services import datasets, training
from services.io import digest
from services.annotations import label_content
from services.recordings import write_registry

SPLIT = {'train': ['rec_0001'], 'val': ['rec_0002'], 'test': ['rec_0003']}


def read(path):
    return json.loads(path.read_text())


@pytest.fixture
def source(tmp_path, monkeypatch):
    import cv2
    import numpy as np
    monkeypatch.setattr(settings, 'ROOT', tmp_path)
    monkeypatch.setattr(settings, 'DATA', tmp_path / 'data')
    records, frames, approvals = {}, {}, []
    for rec in range(1, 4):
        ident = f'rec_{rec:04d}'
        records[ident] = {'recording_id': ident, 'pig_count': None,
                          'farm': 'A', 'building': 'B', 'pen': str(rec)}
        folder = settings.DATA / 'frames' / ident
        (folder / 'labels').mkdir(parents=True)
        plan = {'recording_id': ident, 'complete': True, 'recording_snapshot': records[ident],
                'source_signature': {}, 'config': {}, 'frames': []}
        for number in range(3):
            frame = f'{ident}_F{number:08d}'
            image = folder / (frame + '.jpg')
            pixels = np.full((16, 16, 3), (rec * 60, number * 60, 10), dtype=np.uint8)
            assert cv2.imwrite(str(image), pixels)
            row = {'recording_id': ident, 'frame_id': frame, 'frame_number': number,
                   'filename': image.name, 'pig_count': None, 'width': 16, 'height': 16,
                   'recording_metadata': records[ident], 'source_signature': {}, 'extraction': {},
                   'image_sha256': digest(image)}
            image.with_suffix('.json').write_text(json.dumps(row))
            frames[image.name] = row
            plan['frames'].append(frame)
            if number < 2:
                text = '0 .5 .5 .2 .2\n'
                (folder / 'labels' / (frame + '.txt')).write_text(text)
                canonical = label_content([text.split()], frame)
                approvals.append({'frame_id': frame, 'image_sha256': row['image_sha256'],
                                  'label_sha256': hashlib.sha256(canonical.encode()).hexdigest()})
        (folder / 'extraction.json').write_text(json.dumps(plan))
    write_registry(records)
    reports = settings.DATA / 'imports'
    reports.mkdir()
    (reports / 'ultralytics_fixture.json').write_text(json.dumps({'confirmed_reviewed': True, 'approvals': approvals}))
    exports = settings.DATA / 'exports' / 'fixture'
    exports.mkdir(parents=True)
    (exports / 'manifest.json').write_text(json.dumps({'frames': frames}))
    (tmp_path / 'configs').mkdir()
    (tmp_path / 'configs/split.yaml').write_text(yaml.safe_dump(SPLIT))
    return tmp_path


def prepare(source):
    return datasets.prepare_dataset('experiment')


def label(source, rec=1, frame=0):
    return source / f'data/frames/rec_{rec:04d}/labels/rec_{rec:04d}_F{frame:08d}.txt'


@pytest.mark.parametrize('problem', ['overlap', 'missing_train', 'missing_val', 'unknown'])
def test_invalid_splits_fail_before_writes(source, problem):
    split = {key: list(value) for key, value in SPLIT.items()}
    if problem == 'overlap': split['val'] = split['train']
    if problem == 'missing_train': split['train'] = []
    if problem == 'missing_val': split['val'] = []
    if problem == 'unknown': split['train'] = ['rec_9999']
    (source / 'configs/split.yaml').write_text(yaml.safe_dump(split))
    with pytest.raises(ValueError):
        prepare(source)
    assert not (source / 'results/training/experiment').exists()


@pytest.mark.parametrize('problem', ['missing', 'bad_class', 'bad_coords', 'unapproved', 'empty', 'orphan', 'image'])
def test_bad_annotations_fail_before_output(source, problem):
    target = label(source)
    if problem == 'missing': target.unlink()
    if problem == 'bad_class': target.write_text('1 .5 .5 .2 .2')
    if problem == 'bad_coords': target.write_text('0 2 .5 .2 .2')
    if problem == 'unapproved': target.write_text('0 .4 .5 .2 .2')
    if problem == 'empty': target.write_text('')
    if problem == 'orphan': target.with_name('rec_0001_F99999999.txt').write_text('0 .5 .5 .2 .2')
    if problem == 'image': (target.parent.parent / (target.stem + '.jpg')).write_bytes(b'changed')
    with pytest.raises((ValueError, OSError)):
        prepare(source)
    assert not (source / 'results/training/experiment').exists()


def test_explicit_negatives_only(source):
    label(source).write_text('')
    sidecar = label(source).parent.parent / (label(source).stem + '.json')
    row = read(sidecar)
    row['reviewed_negative'] = True
    sidecar.write_text(json.dumps(row))
    run = prepare(source)
    assert datasets.verify_dataset(run).is_file()
    assert (run / 'dataset/labels/train' / label(source).name).read_text() == ''


def test_legacy_import_reports(source):
    report = source / 'data/imports/ultralytics_fixture.json'
    lines = [{'type': 'dataset', 'task': 'detect', 'class_names': {'0': 'Pig'}}]
    for rec in range(1, 4):
        for number in range(2):
            lines.append({'type': 'image', 'file': f'rec_{rec:04d}_F{number:08d}.jpg',
                          'annotations': {'boxes': [[0, .5, .5, .2, .2]]}})
    export = source / 'legacy.ndjson'
    export.write_text('\n'.join(json.dumps(row) for row in lines))
    report.write_text(json.dumps({'confirmed_reviewed': True, 'source': str(export), 'source_sha256': digest(export)}))
    assert len(datasets.approved_labels()) == 6
    assert prepare(source).is_dir()
    export.write_text('changed')
    with pytest.raises(ValueError, match='Zmieniono'):
        datasets.approved_labels()


def test_unconfirmed_report_does_not_approve_labels(source):
    report = source / 'data/imports/ultralytics_fixture.json'
    row = read(report)
    row['confirmed_reviewed'] = False
    report.write_text(json.dumps(row))
    with pytest.raises(ValueError, match='weryfikacji'):
        prepare(source)


def test_scene_warning_and_duplicate_content(source, capsys):
    from services.recordings import read_registry
    records = read_registry()
    records['rec_0002']['pen'] = records['rec_0001']['pen']
    write_registry(records)
    prepare(source)
    assert 'ta sama ferma, budynek i kojec' in capsys.readouterr().out
    image1 = label(source).parent.parent / (label(source).stem + '.jpg')
    image2 = label(source, rec=2).parent.parent / (label(source, rec=2).stem + '.jpg')
    image2.write_bytes(image1.read_bytes())
    sidecar = image2.with_suffix('.json')
    row = read(sidecar)
    row['image_sha256'] = digest(image2)
    sidecar.write_text(json.dumps(row))
    report = source / 'data/imports/ultralytics_fixture.json'
    approvals = read(report)
    approvals['approvals'][2]['image_sha256'] = row['image_sha256']
    report.write_text(json.dumps(approvals))
    with pytest.raises(ValueError, match='Identyczne zdjęcie'):
        datasets.prepare_dataset('duplicate')


def test_native_yolo_image_to_label_paths(source):
    base = pytest.importorskip('ultralytics.data.base')
    utils = pytest.importorskip('ultralytics.data.utils')
    run = prepare(source)
    images = base.BaseDataset.get_img_files(SimpleNamespace(prefix='', fraction=1.0), str(run / 'dataset/train.txt'))
    labels = utils.img2label_paths(images)
    assert len(images) == 2
    assert all(Path(path).is_symlink() for path in images)
    assert all(Path(path).is_file() and Path(path).parent == run / 'dataset/labels/train' for path in labels)


def test_import_reports_bind_only_accepted_annotations(source):
    from services.annotations import import_annotations
    export = source / 'next.ndjson'
    rows = [{'type': 'dataset', 'task': 'detect', 'class_names': {'0': 'pig'}}]
    for number in range(3):
        rows.append({'type': 'image', 'file': f'rec_0001_F{number:08d}.jpg',
                     'annotations': {'boxes': [[0, .4 if number == 1 else .5, .5, .2, .2]]}})
    export.write_text('\n'.join(json.dumps(row) for row in rows))
    from services.errors import BatchOperationError
    with pytest.raises(BatchOperationError) as failure:
        import_annotations(export, confirmed=True)
    report = failure.value.report
    assert {entry['frame_id'] for entry in report['approvals']} == {'rec_0001_F00000000', 'rec_0001_F00000002'}
    assert report['recordings']['rec_0001']['conflicts'] == 1
    assert len(datasets.recording_samples('rec_0001', datasets.approved_labels())) == 3


def test_split_snapshot_links_and_optional_test(source):
    split = {**SPLIT, 'test': []}
    config = source / 'configs/split.yaml'
    config.write_text(yaml.safe_dump(split))
    run = prepare(source)
    folder = run / 'dataset'
    config.write_text(yaml.safe_dump(SPLIT))
    data = yaml.safe_load(datasets.verify_dataset(run).read_text())
    assert 'test' not in data and not (folder / 'test.txt').exists()
    assert yaml.safe_load((folder / 'experiment.yaml').read_text())['recordings'] == split
    for part in ('train', 'val'):
        paths = (folder / data[part]).read_text().splitlines()
        assert len(paths) == 2
        for entry in paths:
            image = folder / entry
            original = source / 'data/frames' / split[part][0]
            assert image.is_symlink() and image.resolve() == original / image.name
            txt = folder / 'labels' / part / image.with_suffix('.txt').name
            assert txt.is_symlink() and txt.resolve() == original / 'labels' / txt.name
    with pytest.raises(FileExistsError):
        prepare(source)


@pytest.mark.parametrize('changed', ['image', 'label', 'list', 'dataset'])
def test_changes_block_training_before_model_load(source, changed):
    run = prepare(source)
    folder = run / 'dataset'
    path = {'image': next((folder / 'images/train').iterdir()), 'label': label(source),
            'list': folder / 'val.txt', 'dataset': folder / 'dataset.yaml'}[changed]
    path.write_bytes(b'changed')
    with pytest.raises(ValueError):
        datasets.verify_dataset(run)


def test_notebook_train_and_resume_use_saved_dataset(source, monkeypatch):
    import sys
    from unittest.mock import MagicMock

    run = source / 'results/training/experiment'
    source_model = source / 'weights.pt'
    source_model.write_bytes(b'fixture')
    model = MagicMock(task='detect', ckpt_path=source_model)
    api = MagicMock()
    api.YOLO.return_value = model
    monkeypatch.setitem(sys.modules, 'ultralytics', api)
    notebook = read(Path(__file__).resolve().parents[1] / 'pipelines/detekcja_swin/05_trening_zwykly.ipynb')
    code = {c['id']: ''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code'}
    scope = {}
    datasets.save_dataset('fixture', SPLIT, {'train': 40, 'val': 30, 'test': 30})
    monkeypatch.setenv('WANDB_MODE', 'disabled')
    exec(code['setup'], scope)
    scope.update(NAME=run.name, DATASET_NAME='fixture', DATASET_VERSION=1, MODEL=str(source_model),
                 RUN=run, DEVICE='cpu', PARAMETERS={'epochs': 2}, MODE='new', HF_EVERY=0)
    exec(code['new'], scope)
    data = run / 'dataset/dataset.yaml'
    assert model.train.call_args.kwargs['data'] == str(data)
    assert model.train.call_args.kwargs['epochs'] == 2
    assert yaml.safe_load((run / 'model.yaml').read_text())['source_sha256'] == digest(source_model)
    with pytest.raises(FileExistsError):
        exec(code['new'], scope)
    (run / 'weights').mkdir()
    (run / 'weights/last.pt').write_bytes(b'fixture')
    model.ckpt = {'optimizer': {}, 'epoch': 1, 'train_args': {'save_dir': str(run), 'data': str(data)}}
    scope['MODE'] = 'resume'
    exec(code['new'], scope)
    model.train.assert_called_with(resume=True, data=str(data), save_dir=str(run), device='cpu')
    model.ckpt['train_args']['save_dir'] = str(source / 'different_run')
    with pytest.raises(ValueError, match='innego eksperymentu'):
        exec(code['new'], scope)
    model.ckpt['optimizer'] = None
    with pytest.raises(ValueError, match='wznowienie'):
        exec(code['new'], scope)
    assert model.train.call_count == 2 and not (run / '.training.lock').exists()


def test_evaluation_uses_requested_split_and_saves_metrics(source, monkeypatch):
    import sys
    from unittest.mock import MagicMock

    datasets.save_dataset('jasne_v1', SPLIT, {'train': 40, 'val': 30, 'test': 30})
    run = prepare(source)
    (run / 'weights').mkdir()
    best = run / 'weights/best.pt'
    best.write_bytes(b'fixture')
    api = MagicMock()
    api.YOLO.return_value.val.return_value = SimpleNamespace(keys=['mAP'], results_dict={'mAP': .5})
    monkeypatch.setitem(sys.modules, 'ultralytics', api)
    assert training.evaluate(run, 'test') == {'mAP': .5}
    api.YOLO.assert_called_once_with(str(best))
    call = api.YOLO.return_value.val.call_args.kwargs
    assert call['split'] == 'test' and call['data'] != str(run / 'dataset/dataset.yaml')
    assert not Path(call['data']).exists()
    saved = yaml.safe_load((run / call['name'] / 'metrics.yaml').read_text())
    assert saved == {'checkpoint': 'best.pt', 'metrics': {'mAP': .5}}


def test_legacy_experiment_keeps_its_original_manifest(source):
    import csv

    run = source / 'previous_run'
    run.mkdir()
    path = run / 'dataset.yaml'
    path.write_text('train: images/train\nval: images/val\n')
    label_path = label(source)
    image = label_path.parent.parent / (label_path.stem + '.jpg')
    row = {'split': 'train', 'frame_id': image.stem}
    for kind, directory, original in [('image', 'images', image), ('label', 'labels', label_path)]:
        dest = run / 'dataset' / directory / 'train' / original.name
        dest.parent.mkdir(parents=True)
        dest.write_bytes(original.read_bytes())
        row[kind], row[kind + '_sha256'] = str(original), digest(dest)
    manifest = run / 'dataset_manifest.csv'
    with manifest.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    config = run / 'config.yaml'
    config.write_text(json.dumps({'split': SPLIT, 'recordings': datasets.read_registry(),
                                 'immutable_sha256': {p.name: digest(p) for p in (path, manifest)}}))
    (run / 'summary.json').write_text(json.dumps({'config_sha256': digest(config)}))
    assert datasets.verify_dataset(run) == path
    label_path.write_text('changed')
    with pytest.raises(ValueError, match='Zmieniono dane'):
        datasets.verify_dataset(run)


def test_evaluation_cache_and_image_repair_are_temporary(source):
    run = prepare(source)
    original = run / 'dataset/images/val/rec_0002_F00000000.jpg'
    before = digest(original)
    data = datasets.verify_dataset(run)
    with training.evaluation_dataset(data, 'val') as temporary:
        val = Path(yaml.safe_load(temporary.read_text())['val'])
        assert {p.name for p in val.iterdir()} == {p.name for p in original.parent.iterdir()}
        (val / original.name).write_text('simulated repair')
        (temporary.parent / 'labels/val.cache').write_text('temporary cache')
    assert not temporary.parent.exists()
    assert digest(original) == before
    assert not (run / 'dataset/labels/val.cache').exists()


def test_run_identity_and_completed_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, 'ROOT', tmp_path)
    monkeypatch.setenv('WANDB_MODE', 'disabled')
    run = tmp_path / 'results/runs/eating_sequence/example'
    identity = dict(task='eating', dataset_sha256='fixture')
    args = (run, 'resnet18')
    with pytest.raises(KeyboardInterrupt):
        with training.run_session(*args, 'new', {'epochs': 2}, identity, 'eating_sequence'):
            raise KeyboardInterrupt
    (run / 'weights').mkdir()
    (run / 'weights/last.pt').write_bytes(b'fixture')
    (run / 'weights/best.pt').write_bytes(b'fixture')
    before = (run / 'model.yaml').read_bytes()
    assert json.loads((run / 'outcome.json').read_text())['status'] == 'interrupted'
    with pytest.raises(ValueError, match='parametrów'):
        with training.run_session(*args, 'resume', {'epochs': 3}, identity, 'eating_sequence'):
            pytest.fail('Zmieniona konfiguracja')
    with training.run_session(*args, 'resume', {'epochs': 2}, identity, 'eating_sequence') as (_, finish):
        finish('completed')
    assert training.next_mode(run) is None
    with pytest.raises(FileExistsError):
        with training.run_session(*args, 'new', {'epochs': 2}, identity, 'eating_sequence'):
            pytest.fail('Nadpisany run')
    assert (run / 'model.yaml').read_bytes() == before
