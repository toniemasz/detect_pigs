import csv
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from configs import settings
from pipelines import training
from pipelines.common import digest
from pipelines.import_ultralytics import label_content
from pipelines.metadata import write_registry

SPLIT = {'train': ['rec_0001'], 'val': ['rec_0002'], 'test': ['rec_0003']}


def read(path):
    return json.loads(path.read_text())


@pytest.fixture
def source(tmp_path, monkeypatch):
    from PIL import Image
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
            Image.new('RGB', (16, 16), color=(rec * 60, number * 60, 10)).save(image)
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
    (tmp_path / 'architecture.yaml').write_text('nc: 1\n')
    (tmp_path / 'base.pt').write_bytes(b'initial weights')
    return tmp_path


def prepare(source, mode='scratch', **kwargs):
    model = source / ('architecture.yaml' if mode == 'scratch' else 'base.pt')
    return training.prepare_training(SPLIT, mode, model, device='cpu', **kwargs)


def label(source, rec=1, frame=0):
    return source / f'data/frames/rec_{rec:04d}/labels/rec_{rec:04d}_F{frame:08d}.txt'


@pytest.fixture
def fake_yolo(monkeypatch):
    state = SimpleNamespace(calls=[], failure=None, resumable=True, wrong_checkpoint=False)

    class FakeYOLO:
        task = 'detect'

        def __init__(self, model, task):
            state.calls.append(('load', model))
            self.model = SimpleNamespace(yaml={'nc': 1, 'backbone': []})
            self.ckpt_path = model if Path(model).suffix == '.pt' else None
            run = Path(model).parent.parent
            self.ckpt = {'epoch': 0, 'optimizer': {} if state.resumable else None,
                         'train_args': {'save_dir': str(run), 'data': str(run / 'dataset.yaml')}}
            if state.wrong_checkpoint:
                self.ckpt['train_args']['save_dir'] = '/other/experiment'
            self.callbacks = {}

        def add_callback(self, event, callback):
            self.callbacks.setdefault(event, []).append(callback)

        def train(self, **kwargs):
            state.calls.append(('train', kwargs))
            run = Path(kwargs['save_dir'])
            assert (run / 'config.yaml').is_file() and (run / 'dataset_manifest.csv').is_file()
            trainer = SimpleNamespace(save_dir=run, args=SimpleNamespace(**kwargs), device=kwargs['device'],
                                      callbacks=self.callbacks, epoch=0, fitness=.4, best_fitness=.4,
                                      optimizer=SimpleNamespace(param_groups=[{'params': [], 'lr': .001}]))
            for event in ('on_pretrain_routine_start', 'on_train_start'):
                for callback in list(self.callbacks[event]):
                    callback(trainer)
            (run / 'weights').mkdir(exist_ok=True)
            (run / 'weights/best.pt').write_bytes(b'best')
            (run / 'weights/last.pt').write_bytes(b'last')
            (run / 'results.csv').write_text('epoch,train/box_loss,val/box_loss,metrics/mAP50(B),lr/pg0\n1,.5,.6,.4,.001\n2,.4,.5,.6,.0005\n')
            for name in ('train_batch0.jpg', 'val_batch0_labels.jpg', 'val_batch0_pred.jpg', 'results.png', 'keep.jpg'):
                (run / name).write_bytes(b'generated')
            for callback in self.callbacks['on_model_save']:
                callback(trainer)
            if state.failure:
                raise state.failure
            return SimpleNamespace(results_dict={'metrics/precision(B)': .8, 'metrics/recall(B)': .7,
                                                 'metrics/mAP50(B)': .6, 'metrics/mAP50-95(B)': .4})

        def val(self, **kwargs):
            state.calls.append(('val', kwargs))
            folder = Path(kwargs['project']) / kwargs['name']
            (folder / 'val_batch0_pred.jpg').write_bytes(b'preview')
            return SimpleNamespace(results_dict={'metrics/mAP50(B)': .55})

    monkeypatch.setitem(sys.modules, 'ultralytics', SimpleNamespace(YOLO=FakeYOLO))
    return state


def test_available_and_dataset_snapshot(source):
    available = training.available_recordings()
    assert all(row['images'] == 2 and row['boxes'] == 2 and row['error'] is None for row in available.values())
    originals = {p: p.read_bytes() for p in (source / 'data/frames').glob('*/labels/*.txt')}
    run = prepare(source)
    config = read(run / 'config.yaml')
    assert config['split'] == SPLIT and config['counts']['train'] == {'images': 2, 'boxes': 2}
    assert config['parameters'] == {'epochs': 100, 'imgsz': 640, 'batch': 8, 'patience': 20, 'seed': 42, 'device': 'cpu'}
    with (run / 'dataset_manifest.csv').open() as stream:
        manifest = list(csv.DictReader(stream))
    assert len(manifest) == 6
    for sample in manifest:
        image = run / 'dataset/images' / sample['split'] / (sample['frame_id'] + '.jpg')
        copied = run / 'dataset/labels' / sample['split'] / (sample['frame_id'] + '.txt')
        assert image.is_symlink() and not copied.is_symlink()
        assert digest(image) == sample['image_sha256'] and digest(copied) == sample['label_sha256']
    assert all(p.read_bytes() == data for p, data in originals.items())
    second = prepare(source)
    assert (run.name, second.name) == ('train_0001', 'train_0002')
    assert read(run / 'dataset.yaml')['test'] == 'images/test'


@pytest.mark.parametrize('problem', ['overlap', 'missing_train', 'missing_val', 'unknown'])
def test_invalid_splits_fail_before_writes(source, problem):
    split = {key: list(value) for key, value in SPLIT.items()}
    if problem == 'overlap': split['val'] = split['train']
    if problem == 'missing_train': split['train'] = []
    if problem == 'missing_val': split['val'] = []
    if problem == 'unknown': split['train'] = ['rec_9999']
    with pytest.raises(ValueError):
        training.prepare_training(split, 'scratch', source / 'architecture.yaml', device='cpu')
    assert not (source / 'results').exists()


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
    assert training.available_recordings()['rec_0001']['error']
    with pytest.raises((ValueError, OSError)):
        prepare(source)
    assert not (source / 'results').exists()


def test_explicit_negatives_only(source):
    label(source).write_text('')
    sidecar = label(source).parent.parent / (label(source).stem + '.json')
    row = read(sidecar)
    row['reviewed_negative'] = True
    sidecar.write_text(json.dumps(row))
    run = prepare(source)
    assert read(run / 'config.yaml')['counts']['train'] == {'images': 2, 'boxes': 1}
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
    assert len(training.approved_labels()) == 6
    assert prepare(source).is_dir()
    export.write_text('changed')
    assert training.approved_labels() == set()


def test_unconfirmed_report_does_not_approve_labels(source):
    report = source / 'data/imports/ultralytics_fixture.json'
    row = read(report)
    row['confirmed_reviewed'] = False
    report.write_text(json.dumps(row))
    with pytest.raises(ValueError, match='weryfikacji'):
        prepare(source)


def test_scene_warning_and_duplicate_content(source):
    from pipelines.metadata import read_registry
    records = read_registry()
    records['rec_0002']['pen'] = records['rec_0001']['pen']
    write_registry(records)
    run = prepare(source)
    assert read(run / 'config.yaml')['leakage_warnings']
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
    with pytest.raises(ValueError, match='Identyczna zawartość'):
        prepare(source)


@pytest.mark.parametrize('device, cuda, mps, expected', [('auto', True, True, '0'), ('auto', False, True, 'mps'),
                                                       ('auto', False, False, 'cpu'), ('cpu', True, True, 'cpu'),
                                                       ('cuda:1', True, False, '1')])
def test_device_selection(monkeypatch, device, cuda, mps, expected):
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: cuda),
                        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps))))
    assert training.select_device(device) == expected


@pytest.mark.parametrize('mode', ['scratch', 'pretrained', 'finetune'])
def test_training_modes_and_results(source, fake_yolo, mode):
    if mode == 'finetune':
        parent = prepare(source)
        (parent / 'weights').mkdir()
        weights = parent / 'weights/best.pt'
        weights.write_bytes(b'prior experiment')
        run = training.prepare_training(SPLIT, mode, weights, device='cpu')
        assert read(run / 'config.yaml')['source_experiment_id'] == parent.name
    else:
        run = prepare(source, mode)
    config_bytes = (run / 'config.yaml').read_bytes()
    training.train_model(run)
    call = next(call[1] for call in fake_yolo.calls if call[0] == 'train')
    assert call['pretrained'] == (mode != 'scratch') and call['resume'] is False
    assert call['val'] is True and call['save_period'] == -1 and call['cache'] is False
    assert not any(call[0] == 'val' for call in fake_yolo.calls)
    summary = read(run / 'summary.json')
    assert summary['status'] == 'completed' and summary['epochs_completed'] == 2
    assert summary['best_epoch'] == 1
    assert summary['best_epoch_metrics']['metrics/mAP50(B)'] == .4
    assert summary['last_epoch_metrics']['lr/pg0'] == .0005
    assert summary['best_checkpoint_validation']['metrics/recall(B)'] == .7
    assert read(run / 'runtime_01.json')['actual_parameters']['save_dir'] == str(run)
    assert read(run / 'runtime_01.json')['optimizer']['groups'] == [{'lr': .001}]
    assert (run / 'config.yaml').read_bytes() == config_bytes
    assert not list(run.glob('*batch*.jpg')) and (run / 'results.png').exists() and (run / 'keep.jpg').exists()
    with pytest.raises(FileExistsError):
        training.train_model(run)
    with pytest.raises(ValueError, match='wznowić'):
        training.train_model(run, resume=True)


@pytest.mark.parametrize('error,status', [(RuntimeError('mock failure'), 'failed'), (KeyboardInterrupt(), 'interrupted')])
def test_failure_and_real_resume_preserve_history(source, fake_yolo, error, status):
    run = prepare(source)
    immutable = {p: p.read_bytes() for p in (run / 'config.yaml', run / 'dataset.yaml', run / 'dataset_manifest.csv')}
    fake_yolo.failure = error
    with pytest.raises(type(error)):
        training.train_model(run)
    assert read(run / 'summary.json')['status'] == status
    assert not (run / '.training.lock').exists()
    fake_yolo.failure = None
    training.train_model(run, resume=True, device='cpu')
    call = [call[1] for call in fake_yolo.calls if call[0] == 'train'][-1]
    assert call['resume'] is True and 'pretrained' not in call and 'epochs' not in call
    assert call['save_dir'] == str(run)
    summary = read(run / 'summary.json')
    assert summary['status'] == 'completed' and len(summary['attempts']) == 2
    assert summary['attempts'][0]['status'] == status
    assert all(p.read_bytes() == data for p, data in immutable.items())
    assert (run / 'runtime_02.json').exists()


@pytest.mark.parametrize('problem', ['not_resumable', 'wrong_experiment', 'no_last'])
def test_invalid_resume_never_becomes_new_training(source, fake_yolo, problem):
    run = prepare(source)
    fake_yolo.failure = RuntimeError('interrupt')
    with pytest.raises(RuntimeError): training.train_model(run)
    fake_yolo.failure = None
    if problem == 'not_resumable': fake_yolo.resumable = False
    if problem == 'wrong_experiment': fake_yolo.wrong_checkpoint = True
    if problem == 'no_last': (run / 'weights/last.pt').unlink()
    calls = len(fake_yolo.calls)
    with pytest.raises((ValueError, FileNotFoundError)):
        training.train_model(run, resume=True)
    assert all(call[0] != 'train' for call in fake_yolo.calls[calls:])


@pytest.mark.parametrize('changed', ['image', 'source_label', 'snapshot_label', 'config', 'manifest', 'dataset'])
def test_changes_block_training_before_model_load(source, fake_yolo, changed):
    run = prepare(source)
    paths = {'image': label(source).parent.parent / (label(source).stem + '.jpg'),
             'source_label': label(source), 'snapshot_label': run / 'dataset/labels/train' / label(source).name,
             'config': run / 'config.yaml', 'manifest': run / 'dataset_manifest.csv', 'dataset': run / 'dataset.yaml'}
    with paths[changed].open('a') as stream: stream.write(' ')
    with pytest.raises(ValueError): training.train_model(run)
    assert fake_yolo.calls == []


def test_test_evaluation_is_separate(source, fake_yolo):
    run = prepare(source)
    training.train_model(run)
    original = (run / 'summary.json').read_bytes()
    destination = training.test_model(run, device='cpu')
    assert read(destination / 'summary.json')['split'] == 'test'
    assert read(destination / 'summary.json')['checkpoint_sha256'] == digest(run / 'weights/best.pt')
    assert [call[1] for call in fake_yolo.calls if call[0] == 'val'][0]['split'] == 'test'
    assert (run / 'summary.json').read_bytes() == original
    assert not list(destination.glob('*batch*.jpg'))


def test_optional_test_official_choices_and_bad_parameters(source):
    split = {'train': ['rec_0001'], 'val': ['rec_0002'], 'test': []}
    run = training.prepare_training(split, 'pretrained', 'yolo11n.pt', device='cpu')
    assert 'test' not in read(run / 'dataset.yaml')
    assert read(run / 'config.yaml')['model_source']['kind'] == 'official'
    with pytest.raises(ValueError, match='epochs'):
        prepare(source, parameters={'epochs': 0})
    with pytest.raises(ValueError, match='Dotrenowanie'):
        prepare(source, mode='finetune')
    with pytest.raises(ValueError, match='test'):
        training.test_model(run, device='cpu')


def test_native_yolo_image_to_label_paths(source):
    base = pytest.importorskip('ultralytics.data.base')
    utils = pytest.importorskip('ultralytics.data.utils')
    run = prepare(source)
    images = base.BaseDataset.get_img_files(SimpleNamespace(prefix='', fraction=1.0), str(run / 'dataset/images/train'))
    labels = utils.img2label_paths(images)
    assert len(images) == 2
    assert all(Path(path).is_symlink() for path in images)
    assert all(Path(path).is_file() and Path(path).parent == run / 'dataset/labels/train' for path in labels)


def test_import_reports_bind_only_accepted_annotations(source):
    from pipelines.import_ultralytics import import_annotations
    export = source / 'next.ndjson'
    rows = [{'type': 'dataset', 'task': 'detect', 'class_names': {'0': 'pig'}}]
    for number in range(3):
        rows.append({'type': 'image', 'file': f'rec_0001_F{number:08d}.jpg',
                     'annotations': {'boxes': [[0, .4 if number == 1 else .5, .5, .2, .2]]}})
    export.write_text('\n'.join(json.dumps(row) for row in rows))
    report = import_annotations(export, confirmed=True)
    assert {entry['frame_id'] for entry in report['approvals']} == {'rec_0001_F00000000', 'rec_0001_F00000002'}
    assert report['recordings']['rec_0001']['conflicts'] == 1
    assert training.available_recordings()['rec_0001']['images'] == 3


def test_recovery_after_uncaught_process_exit_keeps_unknown_time_null(source, fake_yolo, monkeypatch):
    run = prepare(source)
    fake_yolo.failure = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt): training.train_model(run)
    summary = read(run / 'summary.json')
    summary.update(status='running', ended_at=None)
    summary['attempts'][0].update(status='running', ended_at=None)
    summary['attempts'][0].pop('duration_seconds')
    training.save_json(run / 'summary.json', summary)
    training.save_json(run / '.training.lock', {'pid': 99999999, 'host': training.socket.gethostname()})

    def dead_process(pid, signal):
        assert pid == 99999999 and signal == 0
        raise ProcessLookupError

    monkeypatch.setattr(training.os, 'kill', dead_process)
    fake_yolo.failure = None
    training.train_model(run, resume=True)
    summary = read(run / 'summary.json')
    assert summary['status'] == 'completed'
    assert summary['duration_seconds'] is None
    assert summary['attempts'][0]['status'] == 'interrupted'
    assert summary['attempts'][0]['ended_at'] is None
    assert summary['attempts'][1]['duration_seconds'] >= 0


def test_parallel_run_is_blocked(source, fake_yolo):
    run = prepare(source)
    lock = training.acquire_lock(run)
    before = (run / 'summary.json').read_bytes()
    try:
        with pytest.raises(RuntimeError, match='już uruchomiony'):
            training.train_model(run)
        assert fake_yolo.calls == []
        assert (run / 'summary.json').read_bytes() == before
    finally:
        lock.unlink()


def test_model_load_failure_is_recorded(source, monkeypatch):
    run = prepare(source)
    monkeypatch.setitem(sys.modules, 'ultralytics', None)
    with pytest.raises(ModuleNotFoundError):
        training.train_model(run)
    summary = read(run / 'summary.json')
    assert summary['status'] == 'failed'
    assert 'ModuleNotFoundError' in summary['attempts'][0]['error']
    assert not (run / '.training.lock').exists()


def test_only_logger_callbacks_are_disabled():
    def logger(engine): pass
    def base(engine): pass
    def ours(engine): pass
    logger.__module__ = 'ultralytics.utils.callbacks.wb'
    base.__module__ = 'ultralytics.utils.callbacks.base'
    callbacks = [base, ours, logger]
    engine = SimpleNamespace(callbacks={'on_train_start': callbacks})
    training.disable_loggers(engine)
    assert callbacks == [base, ours]
