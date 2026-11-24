"""Streamlit: ręczna ocena kontaktu i jedzenia, bez uruchamiania modeli."""
from pathlib import Path
import json
from io import StringIO

import cv2
import pandas as pd
from filelock import FileLock
from PIL import Image

from configs import settings
from services.contact import draw_objects
from services.contact_evaluation import contact_review_table, validation_frames
from services.eating import CLASSES, KEY, case_signature, crops, read_frame
from services.io import atomic_write, digest


def save_decision(path, original, table, index, updates, lock, *, manifest=None, manifest_hash=None):
    with FileLock(str(lock)):
        if path.read_bytes() != original or (manifest and digest(manifest) != manifest_hash):
            raise ValueError('Dane zmieniły się w drugim oknie. Odśwież stronę przed zapisem.')
        for column, value in updates.items():
            table.loc[index, column] = value
        atomic_write(path, table.fillna('').to_csv(index=False))


def render():
    import streamlit as st

    st.set_page_config(page_title='Oznaczanie kontaktu i jedzenia', layout='wide')
    st.title('Oznaczanie zdjęć')
    mode = st.sidebar.radio('Co oceniasz?', ['Jedzenie', 'Kontakt z paśnikiem'])
    status_filter = st.sidebar.selectbox('Pokaż przypadki', ['Do oznaczenia', 'Wymagające sprawdzenia', 'Oznaczone', 'Wszystkie', 'Wyłączone'])
    manifest = manifest_hash = None
    frames = None
    if mode == 'Jedzenie':
        root = settings.ROOT / 'results/eating_classification/annotations'
        sessions = sorted(p.parent for p in root.glob('*/cases.json'))
        if not sessions:
            st.info('Najpierw przygotuj przypadki w 02_eating_dataset.ipynb.')
            return
        folder = st.sidebar.selectbox('Sesja oznaczania', sessions, format_func=lambda p: p.name)
        manifest = folder / 'cases.json'
        manifest_hash = digest(manifest)
        payload = json.loads(manifest.read_text())
        cases = {tuple(str(c[k]) for k in KEY): c for c in payload['cases']}
        path = folder / 'review.csv'
        lock = folder / '.review.lock'
        table = pd.read_csv(path, dtype=str, keep_default_na=False)
        if table.duplicated(list(KEY)).any():
            raise ValueError('Powtórzone identyfikatory w arkuszu.')
        for row in table.to_dict('records'):
            key = tuple(row[k] for k in KEY)
            if key not in cases:
                raise ValueError('Arkusz zawiera nieznany przypadek.')
            if payload.get('schema_version', 1) >= 2 and row['case_sha256'] != case_signature(cases[key], payload['parameters']):
                raise ValueError('Arkusz i manifest mają różne wersje. Ponownie przygotuj sesję.')
        active = table.get('active', pd.Series('true', index=table.index)) == 'true'
        reviewed = table['approved'].str.lower() == 'true'
    else:
        runs = sorted(p.parent.parent for p in (settings.ROOT / 'results/training').glob('*/dataset/experiment.yaml'))
        if not runs:
            st.info('Brak przygotowanych zbiorów detekcji.')
            return
        run = st.sidebar.selectbox('Zbiór zapisany przy treningu', runs, format_func=lambda p: p.name)
        part = st.sidebar.selectbox('Część', ['val', 'test'])
        path = settings.ROOT / 'results/pig_feeder_contact/annotations' / f'{run.name}_{part}.csv'
        frames = validation_frames(run, part)
        table = contact_review_table(path, frames)
        lock = str(path) + '.lock'
        active = table['active'] == 'true'
        reviewed = table['at_feeder'].str.lower().isin(['true', 'false'])
    original = path.read_bytes()
    if not pd.read_csv(StringIO(original.decode()), dtype=str, keep_default_na=False).equals(table):
        raise ValueError('Dane zmieniły się w drugim oknie. Odśwież stronę.')
    changed = table.get('status', pd.Series('', index=table.index)) == 'changed'
    choices = {
        'Do oznaczenia': active & ~reviewed,
        'Wymagające sprawdzenia': active & ~reviewed & changed,
        'Oznaczone': active & reviewed,
        'Wszystkie': active,
        'Wyłączone': ~active,
    }
    st.caption(f'Oznaczone: {int((active & reviewed).sum())} / {int(active.sum())} · {path.name}')
    available = table.index[choices[status_filter]].tolist()
    if not available:
        st.info('Brak przypadków w wybranym filtrze.')
        return
    cursor_key = f'cursor:{path}:{status_filter}'
    position = min(st.session_state.get(cursor_key, 0), len(available) - 1)
    selected = st.selectbox('Przypadek', available, index=position,
                           key=f'case:{cursor_key}:{position}:{digest(path)}',
                           format_func=lambda i: f"{table.loc[i].get('frame_id', table.loc[i].get('frame'))} · P{table.loc[i, 'pig_id']}")
    position = available.index(selected)
    row = table.loc[selected]
    if mode == 'Kontakt z paśnikiem' and row['frame'] not in frames:
        st.info('Ta klatka nie należy do wybranego zbioru. Jej wcześniejsza decyzja jest zachowana w arkuszu.')
        return
    if mode == 'Jedzenie':
        case = cases[tuple(row[k] for k in KEY)]
        frame = read_frame(case)
        pigs = case.get('frame_pigs', [dict(id=case['pig_id'], bbox=case['pig'])])
        feeders = case.get('frame_feeders', [dict(id=case['feeder_id'], bbox=case['feeder'])])
        target = case['pig']
        views = crops(frame, case['pig'], case['feeder'])
        if 'frame_pigs' not in case:
            st.caption('Historyczny przypadek zawiera tylko ramkę celu i paśnika. Pełne tło pozostaje widoczne.')
    else:
        info = frames[row['frame']]
        frame = cv2.imread(str(info['image']))
        if frame is None:
            raise OSError(f"Nie można odczytać {info['image']}")
        pigs = [dict(id=i, bbox=box) for i, box in enumerate(info['boxes'], 1)]
        feeders = []
        target = info['boxes'][int(row['pig_id']) - 1] if int(row['pig_id']) else None
        views = {}
    canvas = draw_objects(frame, pigs, feeders)
    if target:
        left, top, right, bottom = map(round, target)
        cv2.rectangle(canvas, (left, top), (right, bottom), (0, 255, 255), 4)
    st.image(Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)),
             caption='Wszystkie dostępne ramki; żółty prostokąt wskazuje ocenianą świnię.', width='stretch')
    if views:
        for column, (variant, crop) in zip(st.columns(2), views.items()):
            column.image(Image.fromarray(crop[..., ::-1]), caption=variant, width='stretch')
    if row.get('previous_label') or row.get('previous_at_feeder'):
        st.info(f"Poprzednia decyzja: {row.get('previous_label') or row.get('previous_at_feeder')}. Sprawdź zmieniony przypadek.")
    if mode == 'Jedzenie':
        labels = {'eating': 'Je', 'not_eating': 'Nie je', 'unknown': 'Nie da się ocenić'}
        options = list(CLASSES)
        current = row['label'] if row['approved'].lower() == 'true' else None
        st.caption('Kontakt z paśnikiem nie oznacza jedzenia. „Nie da się ocenić” jest klasą unknown, a nie brakiem decyzji.')
    else:
        labels = {'true': 'Przy paśniku', 'false': 'Poza paśnikiem', '': 'Do sprawdzenia'}
        options = ['false'] if int(row['pig_id']) == 0 else list(labels)
        current = row['at_feeder']
        if int(row['pig_id']) == 0:
            st.caption('Klatka bez świń: potwierdź brak obiektów.')
    decision = st.radio('Ocena', options, index=options.index(current) if current in options else None,
                        format_func=labels.get, horizontal=True, key=f'decision:{path}:{selected}:{manifest_hash}:{row.get("image_sha256")}:{row.get("label_sha256")}')
    previous, save, following = st.columns(3)
    if previous.button('← Poprzedni', disabled=position == 0):
        st.session_state[cursor_key] = position - 1
        st.rerun()
    if following.button('Pomiń / następny →', disabled=position == len(available) - 1):
        st.session_state[cursor_key] = position + 1
        st.rerun()
    if save.button('Zapisz i przejdź dalej', type='primary', disabled=decision is None or not active.loc[selected]):
        updates = (dict(label=decision, approved='true', status='reviewed') if mode == 'Jedzenie'
                   else dict(at_feeder=decision, status='reviewed' if decision else 'new'))
        save_decision(path, original, table, selected, updates, lock, manifest=manifest, manifest_hash=manifest_hash)
        st.session_state[cursor_key] = position if status_filter in ('Do oznaczenia', 'Wymagające sprawdzenia') else min(position + 1, len(available) - 1)
        st.rerun()


if __name__ == '__main__':
    import subprocess
    import sys
    import streamlit as st
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    if get_script_run_ctx(suppress_warning=True) is None:
        raise SystemExit(subprocess.call([sys.executable, '-m', 'streamlit', 'run', str(Path(__file__).resolve()),
                                         '--server.fileWatcherType', 'none', *sys.argv[1:]]))
    try:
        render()
    except (OSError, ValueError, KeyError) as exc:
        st.error(str(exc))
