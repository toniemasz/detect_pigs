import copy
import json
import pytest
from configs import settings
from services.recordings import (read_registry, write_registry, validate_registry,
                                frame_recording_id)
from services.datasets import validate_split
from services.recordings import load_recordings, save_recordings


@pytest.fixture
def registry(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, 'DATA', tmp_path / 'data')
    monkeypatch.setattr(settings, 'ROOT', tmp_path)
    return {'rec_0001': {'recording_id':'rec_0001','legacy_recording_id':'REC_0001',
                         'pig_count':None,'metadata':{'frame_rate':30}},
            'rec_0002': {'recording_id':'rec_0002','pig_count':0}}


def test_round_trip_backup_and_legacy_view(registry):
    write_registry(registry)
    old=copy.deepcopy(registry)
    legacy=load_recordings()
    assert legacy['REC_0001']['pig_count'] is None
    legacy['REC_0001']['pig_count']=12
    save_recordings(legacy)
    assert read_registry()['rec_0001']['pig_count']==12
    backups=list((settings.DATA/'backups').glob('*.json'))
    assert len(backups)==1
    assert json.loads(backups[0].read_text())==old
    with pytest.raises(ValueError,match='zmienił'):
        write_registry(old,expected=old)
    assert read_registry()['rec_0001']['pig_count']==12


@pytest.mark.parametrize('count',[-1,True,1.5,'2'])
def test_invalid_count_does_not_write(registry,count):
    registry['rec_0001']['pig_count']=count
    with pytest.raises(ValueError):write_registry(registry)
    assert not (settings.DATA/'metadata/recordings.json').exists()


def test_historical_file_never_silently_loaded(registry):
    settings.DATA.mkdir()
    (settings.DATA/'recordings.json').write_text('{}')
    with pytest.raises(ValueError,match='migrację'):read_registry()


@pytest.mark.parametrize('split',[
    {'train':['rec_0001'],'val':['rec_0001'],'test':[]},
    {'train':['rec_0001','rec_0001'],'val':[],'test':[]},
    {'train':['rec_9999'],'val':[],'test':[]},
    {'train':['REC_0001'],'val':[],'test':[]},
    {'train':[], 'val':[], 'tests':[]},
    {'train':'rec_0001', 'val':[], 'test':[]},
])
def test_split_conflicts(registry,split):
    with pytest.raises(ValueError):validate_split(split,registry)


def test_frame_mapping_and_duplicate_source(registry):
    assert frame_recording_id('REC_0001_F000001',registry)=='rec_0001'
    assert frame_recording_id('rec_0002_F000001',registry)=='rec_0002'
    for frame in ['rec_0001_F000001','REC_9999_F000001','REC_0001_Fbad']:
        with pytest.raises(ValueError):frame_recording_id(frame,registry)
    registry['rec_0001']['filepath']='same.mp4'
    registry['rec_0002']['filepath']='same.mp4'
    with pytest.raises(ValueError):validate_registry(registry)

