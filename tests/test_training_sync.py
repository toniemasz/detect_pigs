import hashlib
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from configs import settings
from services import huggingface as hf, wandb_tracking as tracking
from services.io import write_json
from services.training import restore_training


def tree(folder):
    result = {}
    for path in folder.rglob('*'):
        if path.is_file():
            content = path.read_bytes()
            checksum = hashlib.sha1(f'blob {len(content)}\0'.encode() + content).hexdigest()
            result[path.relative_to(folder).as_posix()] = SimpleNamespace(size=len(content), blob_id=checksum, lfs=None)
    return result


def checkpoint(folder):
    for name in ('weights/best.pt', 'weights/last.pt', 'results.csv', 'args.yaml'):
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())


@pytest.mark.parametrize('variant', ['pig_only', 'pig_feeder'])
def test_classification_checkpoint_roundtrip(tmp_path, monkeypatch, variant):
    remote = tmp_path / 'remote'
    key = f'eating_classification/training/demo/{variant}'
    copy = remote / 'results' / key
    checkpoint(copy)
    write_json(copy.parent / 'experiment.json', {'manifest_sha256': 'frozen'})
    write_json(copy / 'wandb/config.yaml', {'ignored': True})
    (copy / 'image.jpg').write_bytes(b'preview')
    monkeypatch.setattr(settings, 'ROOT', tmp_path / 'new-machine')
    monkeypatch.setattr(hf, 'remote_files', lambda revision=hf.BRANCH: ('commit1', tree(remote)))
    monkeypatch.setattr(hf, 'snapshot_download', lambda **kwargs: str(remote))
    run = restore_training(settings.ROOT / 'results' / key)
    assert not (run / 'wandb').exists() and not (run / 'image.jpg').exists()
    assert json.loads((run.parent / 'experiment.json').read_text()) == {'manifest_sha256': 'frozen'}
    assert hf.upload_checkpoint(run, key)['unchanged'] == 5
    (run / 'weights/last.pt').write_bytes(b'next epoch')
    assert hf.upload_checkpoint(run, key)['upload'] == [f'results/{key}/weights/last.pt']
    previous = tree(remote)
    (copy / 'results.csv').write_bytes(b'concurrent writer')
    monkeypatch.setattr(hf, 'remote_files', lambda revision=hf.BRANCH:
                        ('commit1', previous) if revision == 'commit1' else ('commit2', tree(remote)))
    with pytest.raises(RuntimeError, match='Inny proces'):
        hf.upload_checkpoint(run, key, dry_run=False, previous_revision='commit1')
    (copy / 'completed.txt').write_bytes(b'OK')
    with pytest.raises(RuntimeError, match='zakończony'):
        hf.upload_checkpoint(run, key)


def test_wandb_replay_and_offline_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, 'ROOT', tmp_path)
    folder = tmp_path / 'results/training/demo'
    folder.mkdir(parents=True)
    (folder / 'model.yaml').write_text(yaml.safe_dump(dict(run_id='same', task='pig', data={'counts': {'val': 4}})))
    path = folder / 'results.csv'
    path.write_text('epoch,loss\n1,0.2\n')
    monkeypatch.setenv('WANDB_MODE', 'online')
    monkeypatch.setenv('WANDB_ENTITY', 'fixture')
    monkeypatch.setenv('WANDB_API_KEY', 'fixture')
    monkeypatch.setattr(tracking, '_private_project', lambda *args: None)
    rows = []
    active = Mock(step=0, summary={}, config={})
    def log(row, step, commit):
        assert step >= active.step and commit
        active.step = step + 1
        rows.append(row)
    active.log = log
    sdk = Mock()
    sdk.init.return_value = active
    monkeypatch.setitem(sys.modules, 'wandb', sdk)
    callbacks = {}
    model = SimpleNamespace(add_callback=callbacks.__setitem__)
    with tracking.tracking(folder, model):
        callbacks['on_fit_epoch_end'](None)
        with path.open('a') as stream:
            stream.write('2,0.1\n')
        callbacks['on_fit_epoch_end'](None)
        callbacks['on_fit_epoch_end'](None)
    monkeypatch.setenv('WANDB_MODE', 'offline')
    with tracking.tracking(folder, model), path.open('a') as stream:
        stream.write('3,0.08\n')
    monkeypatch.setenv('WANDB_MODE', 'online')
    tracking.sync_training(folder)
    tracking.sync_training(folder)
    assert [row['epoch'] for row in rows] == [1, 2, 3]
    assert active.summary['last_epoch/loss'] == .08
    assert {call.kwargs['id'] for call in sdk.init.call_args_list} == {'same'}
    assert sdk.init.call_args.kwargs['group'] == 'pig'
    active.log_artifact.assert_not_called()
    active.save.assert_not_called()
    monkeypatch.setattr(tracking, '_private_project', Mock(side_effect=ConnectionError))
    with pytest.warns(UserWarning), tracking.tracking(folder):
        pass
    assert sdk.init.call_count == 3


def test_private_project_gate(monkeypatch):
    import requests
    post = Mock()
    monkeypatch.setattr(requests, 'post', post)
    post.return_value.json.side_effect = [
        {'data': {'project': None}},
        {'data': {'upsertModel': {'model': {'access': 'PRIVATE'}}}},
        {'data': {'project': {'access': 'PUBLIC'}}}]
    tracking._private_project('owner', 'fixture')
    assert 'access: "private"' in post.call_args.kwargs['json']['query']
    with pytest.raises(ValueError, match='Private'):
        tracking._private_project('owner', 'fixture')


def test_restore_frozen_detection_on_another_machine(tmp_path, monkeypatch):
    from services import datasets
    from services.io import digest
    from services.recordings import write_registry

    records, samples = {}, {}
    split = {'train': ['rec_0001'], 'val': ['rec_0002'], 'test': []}
    monkeypatch.setattr(settings, 'ROOT', tmp_path)
    monkeypatch.setattr(settings, 'DATA', tmp_path / 'data')
    for ident in ('rec_0001', 'rec_0002'):
        path = settings.DATA / 'frames' / ident / f'{ident}_F00000000.jpg'
        path.parent.mkdir(parents=True)
        path.write_bytes(ident.encode())
        records[ident] = dict(recording_id=ident, farm='A', building='B', pen=ident)
        samples[ident] = [dict(image=path.relative_to(tmp_path).as_posix(), image_sha256=digest(path),
                               pig_label='0 .5 .5 .3 .3\n')]
    write_registry(records)
    item = dict(name='fixture', version=1, purpose='training', recordings=split,
                recording_metadata=records, samples=samples)
    write_json(settings.DATA / 'metadata/datasets.json', {'fixture': [item]})
    key = 'training/portable'
    remote = tmp_path / 'remote'
    original = remote / 'results' / key
    datasets.write_detection_dataset(original, item, split)
    checkpoint(original)
    remote_files = {p: v for p, v in tree(remote).items() if hf.is_result(p)}
    monkeypatch.setattr(hf, 'remote_files', lambda revision: ('sha', remote_files))
    monkeypatch.setattr(hf, 'snapshot_download', lambda **kwargs: str(remote))
    restored = restore_training(tmp_path / 'results' / key)
    data = yaml.safe_load(datasets.verify_dataset(restored).read_text())
    assert data['path'] == str(restored / 'dataset')
    assert yaml.safe_load((original / 'dataset/dataset.yaml').read_text())['path'] != data['path']
    samples['rec_0001'][0]['pig_label'] = ''
    write_json(settings.DATA / 'metadata/datasets.json', {'fixture': [item]})
    monkeypatch.setattr(settings, 'ROOT', tmp_path / 'wrong')
    with pytest.raises((ValueError, FileNotFoundError)):
        restore_training(settings.ROOT / 'results' / key)
    assert not (settings.ROOT / 'results' / key).exists()
