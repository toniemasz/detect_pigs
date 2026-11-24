import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from configs import settings
from services import experiments as ex


@pytest.fixture
def stage(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, 'ROOT', tmp_path)
    path = tmp_path / 'preview'
    path.mkdir()
    (path / 'contacts.csv').write_text('before')
    (path / 'video.mp4').write_bytes(b'video')
    return path


def save(stage, mode='save', name='contact_manual_01', keep=('tables',), **kwargs):
    return ex.save_experiment(stage, mode=mode, name=name, keep=keep, kind='contact',
                              notebook='10_pig_feeder_contact.ipynb', **kwargs)


def answer(monkeypatch, *answers):
    inputs = iter(answers)
    monkeypatch.setattr('builtins.input', lambda _: next(inputs))


def test_preview_and_decline_create_nothing(stage, monkeypatch):
    answer(monkeypatch, '')
    assert save(stage, 'none') is None
    assert save(stage, 'ask') is None
    assert ex.experiment_index() == {}
    assert not (settings.ROOT / 'results').exists()


def test_select_after_preview(stage, monkeypatch):
    answer(monkeypatch, 'tak', 'moja próba', 'video')
    folder = save(stage, 'ask')
    assert set(p.name for p in folder.iterdir()) == {'video.mp4', 'experiment.json'}
    assert list(ex.experiment_index()) == ['moja próba']


def test_conflict_and_versions(stage, monkeypatch, capsys):
    first = save(stage)
    card = (first / 'experiment.json').read_bytes()
    root = settings.ROOT / 'results/experiments'
    index = (root / 'index.json').read_bytes()
    (stage / 'contacts.csv').write_text('after')
    for choices in [('',), ('3',), ('2', 'no')]:
        answer(monkeypatch, *choices)
        assert save(stage) is None
        assert (root / 'index.json').read_bytes() == index
        assert (first / 'experiment.json').read_bytes() == card
    assert 'Eksperyment o nazwie contact_manual_01 już istnieje. Co chcesz zrobić?' in capsys.readouterr().out
    answer(monkeypatch, '1', 'druga_nazwa')
    assert save(stage) == ex.experiment_path('druga_nazwa')
    answer(monkeypatch, '2', 'contact_manual_01')
    second = save(stage)
    assert second == ex.experiment_path('contact_manual_01', 2)
    assert (second / 'contacts.csv').read_text() == 'after'
    assert (second.parent / 'previous/experiment.json').read_bytes() == card
    assert (second.parent / 'previous/contacts.csv').read_text() == 'before'
    ex.add_note('contact_manual_01', 'sprawdzono', 1)
    answer(monkeypatch, 'tak')
    ex.restore_version('contact_manual_01', 1)
    assert ex.experiment_path('contact_manual_01') == first
    assert (first / 'experiment.json').read_bytes() == card
    assert len(ex.experiment_index()['contact_manual_01']['versions']) == 2


def test_failed_save_and_noninteractive_collision(stage, monkeypatch):
    first = save(stage)
    monkeypatch.setattr('builtins.input', Mock(side_effect=EOFError))
    with pytest.raises(RuntimeError, match='odpowiedzi'):
        save(stage)
    answer(monkeypatch, '2', 'contact_manual_01')
    monkeypatch.setattr(ex.shutil, 'copytree', Mock(side_effect=OSError('brak miejsca')))
    with pytest.raises(OSError):
        save(stage)
    assert ex.experiment_path('contact_manual_01') == first
    assert len(ex.experiment_index()['contact_manual_01']['versions']) == 1


def test_protected_sources_and_explicit_import(stage, monkeypatch):
    root = settings.ROOT
    run = root / 'results/training/pig'
    weights = run / 'weights/best.pt'
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b'original model')
    (run / 'results.csv').write_text('epoch,loss\n1,0.3\n')
    (run / 'experiment.json').write_text('{"immutable":true}')
    annotation = root / 'data/frames/rec_0001/feeder/labels/a.txt'
    annotation.parent.mkdir(parents=True)
    annotation.write_text('label')
    assert ex.historical_results() == {run: 'training'}
    assert not (root / 'results/experiments').exists()
    archived = ex.import_historical(run, 'pig')
    assert json.loads((archived / 'experiment.json').read_text())['models'][0]['sha256'] == ex.digest(weights)
    answer(monkeypatch, '2', 'pig')
    save(stage, name='pig')
    for bad in ['../../data', str(weights), '../training/pig']:
        with pytest.raises(ValueError):
            save(stage, name=bad)
    assert weights.read_bytes() == b'original model'
    assert (run / 'experiment.json').read_text() == '{"immutable":true}'
    assert annotation.read_text() == 'label'
    (stage / 'data.json').symlink_to(annotation)
    with pytest.raises(ValueError):
        save(stage, name='symlink')
    assert 'symlink' not in ex.experiment_index()


def test_comparison_requires_same_split(stage):
    for name, signature in [('one', 'a'), ('two', 'a'), ('three', 'b')]:
        save(stage, name=name, keep=['metrics'], data=dict(dataset_sha256=signature, evaluated_split='val'),
             metrics={'F1': .8})
    assert ex.comparison(['one', 'two'])['one']['F1'] == .8
    with pytest.raises(ValueError):
        ex.comparison(['one', 'three'])


@pytest.mark.parametrize('source', ['manual', 'model'])
def test_contact_to_eating_with_both_sources(stage, monkeypatch, source):
    import sys
    from services import contact, eating

    photo = stage / 'frame.jpg'
    feeder_boxes = [dict(id=1, bbox=[1, 1, 4, 4], confidence=None)]
    pig = Mock()
    feeder = Mock(task='detect', names={0: 'feeder'})
    api = Mock()
    api.YOLO.return_value = feeder
    monkeypatch.setitem(sys.modules, 'ultralytics', api)
    monkeypatch.setattr(contact, 'load_pig_model', lambda _: pig)
    import numpy as np
    monkeypatch.setattr(contact, 'detections', lambda _: np.array([[1, 1, 4, 4, .8, 0]]))
    for detector in (pig, feeder):
        detector.predict.return_value = ['result']
    weights = stage / 'feeder.pt'
    weights.write_bytes(b'weights')
    models = contact.load_models(None, weights, source)
    pigs, feeders = contact.detect_objects(models, None, .25, manual=feeder_boxes if source == 'manual' else None)
    assert api.YOLO.call_count == feeder.predict.call_count == int(source == 'model')
    (stage / 'contacts.csv').unlink()
    with contact.contact_files(stage) as write:
        write(photo, 0, contact.assign_contacts(pigs, feeders, 'B', .05), feeders)
    (stage / 'parameters.json').write_text(json.dumps(dict(method='B', feeder_source=source)))
    saved = save(stage, feeder_source=source)
    monkeypatch.setattr(eating, 'read_registry', lambda: {'rec_0001': {}})
    cases, config = eating.collect_cases([saved], {photo: ('rec_0001', 'rec_0001_F00000000')})
    assert config['feeder_source'] == source
    assert cases[0]['feeder'] == [1, 1, 4, 4]


def test_failed_index_publication_keeps_only_old_version(stage, monkeypatch):
    first = save(stage)
    root = settings.ROOT / 'results/experiments'
    before = set(root.iterdir())
    answer(monkeypatch, '2', 'contact_manual_01')
    monkeypatch.setattr(ex, '_write_index', Mock(side_effect=OSError('pełny dysk')))
    with pytest.raises(OSError):
        save(stage)
    assert set(root.iterdir()) == before
    assert ex.experiment_path('contact_manual_01') == first


def test_parallel_saves_keep_both_index_entries(stage):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(2) as pool:
        paths = list(pool.map(lambda name: save(stage, name=name), ['one', 'two']))
    assert set(ex.experiment_index()) == {'one', 'two'}
    assert paths == [ex.experiment_path('one'), ex.experiment_path('two')]


def test_macos_temporary_folder_and_manifest_only(stage):
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / 'rows.csv').write_text('row')
        saved = save(folder)
        assert (saved / 'rows.csv').is_file()
        saved = save(folder, name='sam opis', keep=[])
        assert set(p.name for p in saved.iterdir()) == {'experiment.json'}


def test_training_none_keeps_checkpoints_and_resume_data(stage):
    for filename in ('best.pt', 'last.pt', 'results.csv', 'args.yaml'):
        (stage / filename).write_text(filename)
    assert ex.save_training_card(stage, mode='none', name='training', keep=[], notebook='train.ipynb') is None
    for filename in ('best.pt', 'last.pt', 'results.csv', 'args.yaml'):
        assert (stage / filename).read_text() == filename
    assert not (settings.ROOT / 'results').exists()
