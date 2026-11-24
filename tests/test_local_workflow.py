import copy
import json
import sys
import zipfile
from pathlib import Path
import pytest
from configs import settings
from services.recordings import read_registry, write_registry, missing_fields
from services.recordings import discover_recordings
from services.frames import extract_frames, resume_extraction, rebuild_extraction, verify_extraction
from services.exports import export_recordings


@pytest.fixture
def local(tmp_path, monkeypatch):
    import cv2
    import numpy as np
    monkeypatch.setattr(settings, 'ROOT', tmp_path)
    monkeypatch.setattr(settings, 'DATA', tmp_path/'data')
    folder=settings.DATA/'videos';folder.mkdir(parents=True)
    video=folder/'source.avi'
    writer=cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 10, (32,32))
    assert writer.isOpened()
    for index in range(10):
        writer.write(np.full((32,32,3), index*20, dtype=np.uint8))
    writer.release()
    return video


def register(local, complete=True):
    report=discover_recordings()
    assert report['added']==['rec_0001']
    if complete:
        records=read_registry()
        records['rec_0001'].update(recording_date='2026-01-01', farm='test farm',
             building='A',pen='1',camera='test camera',camera_position='top',
             recording_type='pen',pig_count=12)
        write_registry(records)
    return 'rec_0001'


def test_discovery_and_missing_nulls(local):
    ident=register(local,False)
    row=read_registry()[ident]
    assert row['pig_count'] is None
    assert 'pig_count' in missing_fields(row)
    assert discover_recordings()['added']==[]
    row['pig_count']=0
    assert 'pig_count' not in missing_fields(row)
    (local.parent/'broken.mp4').write_bytes(b'not a video')
    from services.errors import BatchOperationError
    with pytest.raises(BatchOperationError) as failure:
        discover_recordings()
    report=failure.value.report
    assert report['errors'] and report['added']==[]
    assert len(read_registry())==1
    with pytest.raises(ValueError,match='metadane'):extract_frames(ident,.3)
    assert not (settings.DATA/'frames').exists()


def test_frames_have_metadata_and_are_idempotent(local):
    ident=register(local)
    original=local.read_bytes()
    result=extract_frames(ident,.3)
    assert result['frames']==4
    plan,rows=verify_extraction(ident)
    assert [r['frame_number'] for _,_,r in rows]==[0,3,6,9]
    assert [r['timestamp_seconds'] for _,_,r in rows]==[0,.3,.6,.9]
    assert all(r['pig_count']==12 and r['visible_pig_count'] is None for _,_,r in rows)
    assert all(r['recording_metadata']['recording_id']==ident for _,_,r in rows)
    times=[p.stat().st_mtime_ns for image,sidecar,_ in rows for p in (image,sidecar)]
    assert resume_extraction(ident)['already_complete']
    assert times==[p.stat().st_mtime_ns for image,sidecar,_ in rows for p in (image,sidecar)]
    with pytest.raises(FileExistsError):extract_frames(ident,.5)
    records=read_registry();records[ident]['pig_count']=13;write_registry(records)
    with pytest.raises(ValueError,match='Zmieniono'):resume_extraction(ident)
    assert local.read_bytes()==original
    # Paczka zachowuje historyczny snapshot, nie późniejszą edycję rejestru.
    folder=export_recordings([ident], name='fixture')
    manifest=json.loads((folder/'manifest.json').read_text())
    assert manifest['frame_count']==4
    assert all(row['pig_count']==12 for row in manifest['frames'].values())
    with zipfile.ZipFile(folder/'images.zip') as archive:
        assert set(archive.namelist())==set(manifest['frames'])
        assert all(name.endswith('.jpg') for name in archive.namelist())
        assert all(archive.read(image.name)==image.read_bytes() for image,_,_ in rows)
    assert len(list((folder/'metadata').glob('*.json')))==5
    with pytest.raises(FileExistsError):export_recordings([ident], name='fixture')


def test_export_selection_history_and_new_extraction(local):
    from services import exports
    ident = register(local)
    assert exports.pending_recordings() == []
    extract_frames(ident, .5)
    first = exports.export_recordings(exports.pending_recordings(), name='first')
    assert exports.exported_extractions([ident]) == {ident: [first.resolve()]}
    assert exports.pending_recordings() == []
    second = exports.export_recordings(exports.completed_recordings(), name='second')
    assert len(exports.exported_extractions([ident])[ident]) == 2
    with pytest.raises(FileExistsError): exports.export_recordings([ident], name='first')
    with pytest.raises(ValueError, match='Nieznane'): exports.export_recordings(['rec_9999'], name='unknown')
    rebuild_extraction(ident, .25)
    assert exports.exported_extractions([ident]) == {ident: []}
    updated = exports.export_recordings(exports.pending_recordings(), name='updated')
    assert json.loads((updated / 'manifest.json').read_text())['frame_count'] == 4
    assert first.is_dir() and second.is_dir()
    (updated / 'images.zip').unlink()
    assert exports.pending_recordings() == [ident]


def test_export_launcher_uses_inline_parameters(monkeypatch):
    import runpy
    from services import exports
    calls = []
    monkeypatch.setattr(exports, 'export_recordings', lambda ids, name=None: calls.append((ids, name)))
    namespace = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'pipelines/anotacje/03_export_ultralytics.py'), run_name='__main__')
    assert calls == [(namespace['RECORDING_IDS'], namespace['EXPORT_NAME'])]

def test_resume_after_interruption(local,monkeypatch):
    from services import frames as video
    ident=register(local)
    actual=video.write_new
    def fail_before_jpg(path,content):
        if path.suffix=='.jpg':raise OSError('simulated interruption')
        return actual(path,content)
    monkeypatch.setattr(video,'write_new',fail_before_jpg)
    with pytest.raises(OSError):extract_frames(ident,.3)
    with pytest.raises(ValueError):export_recordings([ident], name='incomplete')
    monkeypatch.setattr(video,'write_new',actual)
    assert resume_extraction(ident)['frames']==4
    assert len(verify_extraction(ident)[1])==4


def test_overwrite_replaces_only_selected_frames(local):
    ident = register(local)
    original = local.read_bytes()
    extract_frames(ident, .3)
    exported = export_recordings([ident], name='before_overwrite')
    archive = (exported / 'images.zip').read_bytes()
    folder = settings.DATA / 'frames' / ident
    (folder / 'obsolete.jpg').write_bytes(b'old frame')
    other = settings.DATA / 'frames' / 'rec_0002'
    other.mkdir()
    (other / 'keep.jpg').write_bytes(b'keep')
    result = rebuild_extraction(ident, .5)
    assert result['frames'] == 2 and not result['already_complete']
    assert not (folder / 'obsolete.jpg').exists()
    plan, rows = verify_extraction(ident)
    assert [row['frame_number'] for _, _, row in rows] == [0, 5]
    assert plan['config']['interval_seconds'] == .5
    assert (other / 'keep.jpg').read_bytes() == b'keep'
    assert local.read_bytes() == original
    assert (exported / 'images.zip').read_bytes() == archive
    records = read_registry()
    records[ident]['pig_count'] = None
    write_registry(records)
    manifest = (folder / 'extraction.json').read_bytes()
    with pytest.raises(ValueError, match='metadane'):
        rebuild_extraction(ident, 1)
    assert (folder / 'extraction.json').read_bytes() == manifest


def test_extract_launcher_import_does_not_process_data(monkeypatch):
    import runpy
    from services import frames
    def unexpected(*args, **kwargs): pytest.fail('Import launchera nie może wykonywać ekstrakcji.')
    monkeypatch.setattr(frames, 'extract_frames', unexpected)
    namespace = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'pipelines/dane/02_extract_frames.py'))
    assert namespace['RECORDING_IDS'] == ['rec_0001']
    assert 'OVERWRITE' not in namespace and 'MODE' not in namespace


def test_interactive_roi_crop_resume_and_cancel(local, monkeypatch):
    import cv2
    ident = register(local)
    from pipelines.dane import roi
    selections = []
    def select(frame, recording_id):
        selections.append(frame.shape)
        return (2, 3, 16, 12)
    monkeypatch.setattr(roi, '_select_preview_roi', select)
    result = extract_frames(ident, .5, roi=roi.select_video_roi(local, ident))
    assert result['frames'] == 2
    assert selections == [(32, 32, 3)]
    assert read_registry()[ident]['extraction_roi'] == [2, 3, 16, 12]
    plan, rows = verify_extraction(ident)
    assert plan['config']['roi'] == [2, 3, 16, 12]
    assert all(cv2.imread(str(image)).shape[:2] == (12, 16) for image, _, _ in rows)
    assert resume_extraction(ident)['already_complete']
    assert len(selections) == 1
    manifest = (settings.DATA / 'frames' / ident / 'extraction.json')
    original = manifest.read_bytes()
    monkeypatch.setattr(roi, '_select_preview_roi', lambda *args: None)
    with pytest.raises(ValueError, match='anulowano'):
        rebuild_extraction(ident, .5, roi=roi.select_video_roi(local, ident))
    assert manifest.read_bytes() == original


def test_polygon_selection_crops_masks_and_saves(local, monkeypatch):
    import cv2
    from pipelines.dane import roi
    ident = register(local)
    polygon = [[2, 3], [18, 3], [2, 15]]
    monkeypatch.setattr(roi, '_select_preview_roi', lambda *args: {'polygon': polygon})
    extract_frames(ident, .5, **roi.select_video_roi(local, ident))
    plan, rows = verify_extraction(ident)
    assert plan['config']['roi'] == [2, 3, 17, 13]
    assert plan['config']['polygon'] == polygon
    assert read_registry()[ident]['extraction_polygon'] == polygon
    image = cv2.imread(str(rows[-1][0]))
    assert image.shape[:2] == (13, 17)
    assert image[1, 1].min() > 90
    assert image[11, 15].max() < 10
    assert resume_extraction(ident)['already_complete']


@pytest.mark.parametrize('damage',['jpg','sidecar','missing'])
def test_corruption_blocks_upload(local,damage):
    ident=register(local)
    extract_frames(ident,.3)
    _,rows=verify_extraction(ident)
    image,sidecar,row=rows[0]
    if damage=='jpg':image.write_bytes(b'corrupt')
    elif damage=='missing':sidecar.unlink()
    else:
        row['pig_count']=999
        sidecar.write_text(json.dumps(row))
    with pytest.raises((ValueError,OSError)):
        export_recordings([ident], name='bad')
    assert not (settings.DATA/'exports/bad').exists()


def test_nulls_explicit_and_no_services(local,monkeypatch):
    import builtins
    original=builtins.__import__
    def guarded(name,*args,**kwargs):
        if name.split('.')[0] in {'fiftyone','httpx','ultralytics'}:
            raise AssertionError('External service/model imported')
        return original(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',guarded)
    ident=register(local,False)
    extract_frames(ident,.5,allow_missing=True)
    _,rows=verify_extraction(ident)
    assert all(row['pig_count'] is None for _,_,row in rows)
    export_recordings([ident], name='offline')


def test_changed_source_is_rejected(local):
    import os
    ident=register(local)
    stat=local.stat()
    os.utime(local,ns=(stat.st_atime_ns,stat.st_mtime_ns+1000000))
    with pytest.raises(ValueError,match='zmienił'):extract_frames(ident,.3)
    assert not (settings.DATA/'frames').exists()


def test_streamlit_edits_metadata_only(local):
    AppTest=pytest.importorskip('streamlit.testing.v1').AppTest
    app=Path(__file__).resolve().parents[1]/'pipelines/dane/01_metadata.py'
    at=AppTest.from_file(str(app), default_timeout=15).run()
    assert not at.exception and not at.error
    assert not (settings.DATA / 'metadata/recordings.json').exists()
    next(b for b in at.button if b.label == 'Wczytaj nowe nagrania / odśwież').click().run()
    assert not at.exception and not at.error
    values={'Data (RRRR-MM-DD)':'2026-01-01','Gospodarstwo':'test farm',
            'Budynek':'A','Kojec':'1','Kamera':'test camera',
            'Położenie kamery':'top','Typ nagrania':'pen',
            'Rzeczywista liczba świń w nagraniu (puste = brak)':'12'}
    for field in at.text_input:
        if field.label in values:field.set_value(values[field.label])
    next(b for b in at.button if b.label=='Zapisz metadane z backupem').click().run()
    assert not at.exception and not at.error
    assert read_registry()['rec_0001']['pig_count']==12
    assert not any(b.label in ('Rozpocznij ekstrakcję', 'Utwórz images.zip i lokalny manifest') for b in at.button)
    assert not (settings.DATA/'frames').exists()
    assert not (settings.DATA/'exports').exists()


def test_export_reviewed_zip_import_and_prepare_yolo_lists(local, monkeypatch):
    """Dwa syntetyczne nagrania przechodzą przez etapy 02–05, bez modelu i okien."""
    import runpy
    import cv2
    import numpy as np
    import yaml
    from pipelines.anotacje import import_dialog
    from services.datasets import prepare_dataset, verify_dataset

    train = register(local)
    other = local.with_name('second.avi')
    writer = cv2.VideoWriter(str(other), cv2.VideoWriter_fourcc(*'MJPG'), 10, (32, 32))
    assert writer.isOpened()
    try:
        for _ in range(5):
            writer.write(np.full((32, 32, 3), 111, dtype=np.uint8))
    finally:
        writer.release()
    val, = discover_recordings()['added']
    records = read_registry()
    records[val].update(recording_date='2026-01-02', farm='test farm', building='A',
                        pen='2', camera='test camera', camera_position='top',
                        recording_type='pen', pig_count=2)
    write_registry(records)
    for ident in (train, val):
        extract_frames(ident, .5, roi=[2, 2, 16, 16])
    package = export_recordings([train, val], name='for_review')
    annotated_zip = settings.ROOT / 'reviewed.zip'
    with zipfile.ZipFile(package / 'images.zip') as exported, zipfile.ZipFile(annotated_zip, 'w') as annotated:
        annotated.writestr('data.yaml', 'names: [pig]\n')
        for ident in (train, val):
            image = f'{ident}_F00000000.jpg'
            assert image in exported.namelist()
            annotated.writestr(f'labels/train/{Path(image).stem}.txt', '0 .5 .5 .2 .2\n')

    monkeypatch.setattr(import_dialog, 'choose_source', lambda: annotated_zip)
    monkeypatch.setattr(import_dialog, 'confirm_annotations', lambda: True)
    script = Path(__file__).resolve().parents[1] / 'pipelines/anotacje/04_import_ultralytics.py'
    runpy.run_path(str(script), run_name='__main__')
    split = settings.ROOT / 'configs/split.yaml'
    split.parent.mkdir()
    split.write_text(yaml.safe_dump({'train': [train], 'val': [val], 'test': []}))
    run = prepare_dataset('test_zip')
    data = yaml.safe_load(verify_dataset(run).read_text())
    for part, ident in [('train', train), ('val', val)]:
        entries = (run / 'dataset' / data[part]).read_text().splitlines()
        assert entries == [f'./images/{part}/{ident}_F00000000.jpg']
        link = run / 'dataset/labels' / part / f'{ident}_F00000000.txt'
        assert link.is_symlink() and link.resolve().parent == settings.DATA / 'frames' / ident / 'labels'
    assert 'test' not in data
