import copy
import json
import sys
import zipfile
from pathlib import Path
import pytest
from configs import settings
from pipelines.metadata import read_registry, write_registry, missing_fields
from pipelines.video import discover_recordings, extract_frames, verify_extraction
from pipelines.upload import export_upload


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
    report=discover_recordings()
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
    assert extract_frames(ident,.3)['already_complete']
    assert times==[p.stat().st_mtime_ns for image,sidecar,_ in rows for p in (image,sidecar)]
    with pytest.raises(ValueError,match='Zmieniono'):extract_frames(ident,.5)
    records=read_registry();records[ident]['pig_count']=13;write_registry(records)
    with pytest.raises(ValueError,match='Zmieniono'):extract_frames(ident,.3)
    assert local.read_bytes()==original
    # Paczka zachowuje historyczny snapshot, nie późniejszą edycję rejestru.
    folder=export_upload('fixture',[ident])
    manifest=json.loads((folder/'manifest.json').read_text())
    assert manifest['frame_count']==4
    assert all(row['pig_count']==12 for row in manifest['frames'].values())
    with zipfile.ZipFile(folder/'images.zip') as archive:
        assert set(archive.namelist())==set(manifest['frames'])
        assert all(name.endswith('.jpg') for name in archive.namelist())
        assert all(archive.read(image.name)==image.read_bytes() for image,_,_ in rows)
    assert len(list((folder/'metadata').glob('*.json')))==5
    with pytest.raises(FileExistsError):export_upload('fixture',[ident])


def test_export_modes_history_and_new_extraction(local):
    from pipelines.upload import exported_extractions, run_export
    ident = register(local)
    assert run_export(mode='pending', recording_ids=[]) is None
    extract_frames(ident, .5)
    first = run_export(mode='pending', recording_ids=[], name='first')
    manifest = json.loads((first / 'manifest.json').read_text())
    assert manifest['export_path'] == str(first.resolve())
    assert manifest['recording_ids'] == [ident]
    assert exported_extractions([ident]) == {ident: [first.resolve()]}
    assert run_export(mode='pending', recording_ids=[], name='nothing') is None
    second = run_export(mode='all', recording_ids=[], name='second')
    assert len(exported_extractions([ident])[ident]) == 2
    third = run_export(mode='selected', recording_ids=[ident, ident])
    assert third.name.startswith('export_') and third.is_dir()
    with pytest.raises(FileExistsError):
        run_export(mode='selected', recording_ids=[ident], name='first')
    with pytest.raises(ValueError, match='Nieznane'):
        run_export(mode='selected', recording_ids=['rec_9999'], name='unknown')
    extract_frames(ident, .25, overwrite=True)
    assert exported_extractions([ident]) == {ident: []}
    updated = run_export(mode='pending', recording_ids=[], name='updated')
    assert json.loads((updated / 'manifest.json').read_text())['frame_count'] == 4
    assert first.is_dir() and second.is_dir() and third.is_dir()
    (updated / 'images.zip').unlink()
    assert exported_extractions([ident]) == {ident: []}
    replacement = run_export(mode='pending', recording_ids=[], name='replacement')
    assert (replacement / 'images.zip').is_file()


def test_export_launcher_uses_inline_parameters(monkeypatch):
    import runpy
    from pipelines import upload
    calls = []
    monkeypatch.setattr(upload, 'run_export', lambda **kwargs: calls.append(kwargs))
    namespace = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'pipelines/03_export_ultralytics.py'),
                              run_name='__main__')
    assert calls == [{'mode': namespace['MODE'], 'recording_ids': namespace['RECORDING_IDS'],
                      'name': namespace['EXPORT_NAME']}]


def test_resume_after_interruption(local,monkeypatch):
    from pipelines import video
    ident=register(local)
    actual=video._write_new
    def fail_before_jpg(path,content):
        if path.suffix=='.jpg':raise OSError('simulated interruption')
        return actual(path,content)
    monkeypatch.setattr(video,'_write_new',fail_before_jpg)
    with pytest.raises(OSError):extract_frames(ident,.3)
    with pytest.raises(ValueError):export_upload('incomplete',[ident])
    monkeypatch.setattr(video,'_write_new',actual)
    assert extract_frames(ident,.3)['frames']==4
    assert len(verify_extraction(ident)[1])==4


def test_overwrite_replaces_only_selected_frames(local):
    ident = register(local)
    original = local.read_bytes()
    extract_frames(ident, .3)
    exported = export_upload('before_overwrite', [ident])
    archive = (exported / 'images.zip').read_bytes()
    folder = settings.DATA / 'frames' / ident
    (folder / 'obsolete.jpg').write_bytes(b'old frame')
    other = settings.DATA / 'frames' / 'rec_0002'
    other.mkdir()
    (other / 'keep.jpg').write_bytes(b'keep')
    result = extract_frames(ident, .5, overwrite=True)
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
        extract_frames(ident, 1, overwrite=True)
    assert (folder / 'extraction.json').read_bytes() == manifest


@pytest.mark.parametrize('mode, expected', [
    ('selected', ['rec_0002']), ('pending', ['rec_0002']),
    ('all', ['rec_0001', 'rec_0002']),
])
def test_extract_launcher_uses_inline_parameters(monkeypatch, mode, expected):
    import runpy
    namespace = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'pipelines/02_extract_frames.py'))
    from pipelines.extraction import run_extraction
    from pipelines import metadata, video
    namespace['MODE'] = mode
    namespace['RECORDING_IDS'] = ['rec_0002', 'rec_0002']
    namespace['INTERVAL_SECONDS'] = .7
    namespace['OVERWRITE'] = True
    namespace['ALLOW_MISSING'] = True
    namespace['USE_SAVED_ROI'] = False
    monkeypatch.setattr(metadata, 'read_registry', lambda: {'rec_0001': {}, 'rec_0002': {}})
    monkeypatch.setattr(video, 'pending_recordings', lambda: ['rec_0002'])
    calls = []
    monkeypatch.setattr(video, 'extract_frames', lambda *args, **kwargs: calls.append((args, kwargs)))
    run_extraction(mode=namespace['MODE'], recording_ids=namespace['RECORDING_IDS'],
                   interval_seconds=namespace['INTERVAL_SECONDS'],
                   overwrite=namespace['OVERWRITE'], allow_missing=namespace['ALLOW_MISSING'],
                   select_roi=namespace['SELECT_ROI'], use_saved_roi=namespace['USE_SAVED_ROI'])
    assert calls == [((ident, .7), {'allow_missing': True, 'select_roi': True, 'use_saved_roi': False,
                                 'overwrite': True}) for ident in expected]


def test_interactive_roi_crop_resume_and_cancel(local, monkeypatch):
    import cv2
    ident = register(local)
    from pipelines import roi
    selections = []
    def select(frame, recording_id):
        selections.append(frame.shape)
        return (2, 3, 16, 12)
    monkeypatch.setattr(roi, '_select_preview_roi', select)
    result = extract_frames(ident, .5, select_roi=True)
    assert result['frames'] == 2
    assert selections == [(32, 32, 3)]
    assert read_registry()[ident]['extraction_roi'] == [2, 3, 16, 12]
    plan, rows = verify_extraction(ident)
    assert plan['config']['roi'] == [2, 3, 16, 12]
    assert all(cv2.imread(str(image)).shape[:2] == (12, 16) for image, _, _ in rows)
    assert extract_frames(ident, .5, select_roi=True)['already_complete']
    assert len(selections) == 1
    manifest = (settings.DATA / 'frames' / ident / 'extraction.json')
    original = manifest.read_bytes()
    monkeypatch.setattr(roi, '_select_preview_roi', lambda *args: None)
    with pytest.raises(ValueError, match='anulowano'):
        extract_frames(ident, .5, select_roi=True, overwrite=True)
    assert manifest.read_bytes() == original


def test_polygon_selection_crops_masks_and_saves(local, monkeypatch):
    import cv2
    from pipelines import roi
    ident = register(local)
    polygon = [[2, 3], [18, 3], [2, 15]]
    monkeypatch.setattr(roi, '_select_preview_roi', lambda *args: {'polygon': polygon})
    extract_frames(ident, .5, select_roi=True)
    plan, rows = verify_extraction(ident)
    assert plan['config']['roi'] == [2, 3, 17, 13]
    assert plan['config']['polygon'] == polygon
    assert read_registry()[ident]['extraction_polygon'] == polygon
    image = cv2.imread(str(rows[-1][0]))
    assert image.shape[:2] == (13, 17)
    assert image[1, 1].min() > 90
    assert image[11, 15].max() < 10
    assert extract_frames(ident, .5, use_saved_roi=True)['already_complete']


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
        export_upload('bad',[ident])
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
    export_upload('offline',[ident])


def test_changed_source_is_rejected(local):
    import os
    ident=register(local)
    stat=local.stat()
    os.utime(local,ns=(stat.st_atime_ns,stat.st_mtime_ns+1000000))
    with pytest.raises(ValueError,match='zmienił'):extract_frames(ident,.3)
    assert not (settings.DATA/'frames').exists()


def test_streamlit_edits_metadata_only(local):
    AppTest=pytest.importorskip('streamlit.testing.v1').AppTest
    app=Path(__file__).resolve().parents[1]/'pipelines/01_metadata.py'
    at=AppTest.from_file(str(app), default_timeout=15).run()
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
