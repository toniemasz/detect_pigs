"""Streamlit: ręczna ocena kontaktu i jedzenia, bez uruchamiania modeli."""
from pathlib import Path
import json
from io import BytesIO
from streamlit import cache_resource
from hashlib import sha256

import cv2
import pandas as pd
from filelock import FileLock
from PIL import Image

from configs import settings
from services.contact import draw_objects
from services.contact_evaluation import contact_review_table, validation_frames
from services.eating import CLASSES, KEY, case_signature, crops, read_frame
from services.io import atomic_write, digest


@cache_resource(max_entries=1, show_spinner=False)
def load_cases(manifest, revision):
    raw = manifest.read_bytes()
    payload = json.loads(raw)
    cases = {tuple(str(c[k]) for k in KEY): c for c in payload['cases']}
    signatures = ({key: case_signature(case, payload['parameters']) for key, case in cases.items()}
                  if payload.get('schema_version', 1) >= 2 else None)
    return cases, signatures, sha256(raw).hexdigest()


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
    if error := st.session_state.pop('annotation_error', None):
        st.error(error)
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
        stat = manifest.stat()
        cases, signatures, manifest_hash = load_cases(manifest, (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
        path = folder / 'review.csv'
        lock = folder / '.review.lock'
        original = path.read_bytes()
        table = pd.read_csv(BytesIO(original), dtype=str, keep_default_na=False)
        keys = list(table[list(KEY)].itertuples(index=False, name=None))
        if len(set(keys)) != len(keys):
            raise ValueError('Powtórzone identyfikatory w arkuszu.')
        if any(key not in cases for key in keys):
            raise ValueError('Arkusz zawiera nieznany przypadek.')
        if signatures is not None and any(signatures[k] != value for k, value in zip(keys, table['case_sha256'])):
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
        if not pd.read_csv(BytesIO(original), dtype=str, keep_default_na=False).equals(table):
            raise ValueError('Dane zmieniły się w drugim oknie. Odśwież stronę.')
    revision = sha256(original).hexdigest()
    changed = table.get('status', pd.Series('', index=table.index)) == 'changed'
    choices = {
        'Do oznaczenia': active & ~reviewed,
        'Wymagające sprawdzenia': active & ~reviewed & changed,
        'Oznaczone': active & reviewed,
        'Wszystkie': active,
        'Wyłączone': ~active,
    }
    total = int(active.sum())
    done = int((active & reviewed).sum())
    if mode == 'Jedzenie':
        photos = table.loc[active, ['recording_id', 'frame_id']].assign(reviewed=reviewed)
        complete = photos.groupby(['recording_id', 'frame_id'], sort=False)['reviewed'].all()
        for label, marked, count in (
            ('Ukończone zdjęcia', int(complete.sum()), len(complete)),
            ('Oznaczone obiekty świń', done, total),
        ):
            progress = marked / count if count else 0.0
            st.progress(progress, text=f'{label} · {marked} z {count} ({progress:.1%}) · Pozostało {count - marked}')
    else:
        st.caption(f'Oznaczone: {done} / {total} · {path.name}')
    available = table.index[choices[status_filter]].tolist()
    cursor_key = f'cursor:{path}:{status_filter}'
    history_key = f'history:{cursor_key}:{manifest_hash}'
    revisit_key = f'revisit:{history_key}'
    history = st.session_state.get(history_key, [])
    if mode == 'Jedzenie' and history:
        indices = {tuple(row): i for i, row in zip(table.index, table[list(KEY)].itertuples(index=False, name=None))}
        history = [key for key in history if key in indices and active.loc[indices[key]]]

    def go_back():
        key = history[-1]
        st.session_state[history_key] = history[:-1]
        st.session_state[revisit_key] = key
        st.session_state[cursor_key] = 0
        st.session_state['case_navigation'] = st.session_state.get('case_navigation', 0) + 1
        st.rerun()

    if mode == 'Jedzenie' and (revisit := st.session_state.get(revisit_key)):
        match = table.index[(table[list(KEY)] == list(revisit)).all(axis=1) & active]
        if len(match):
            available = sorted(set(available) | {match[0]})
            st.session_state[cursor_key] = available.index(match[0])
    if not available:
        if history and st.button('← Poprzedni'):
            go_back()
        st.info('Brak przypadków w wybranym filtrze.')
        return
    position = min(st.session_state.get(cursor_key, 0), len(available) - 1)
    names = (table['frame_id' if mode == 'Jedzenie' else 'frame'] + ' · P' + table['pig_id']).to_dict()
    selected = st.selectbox('Przypadek', available, index=position,
                           key=f'case:{cursor_key}:{position}:{revision}:{st.session_state.get("case_navigation", 0)}',
                           format_func=names.__getitem__)
    position = available.index(selected)
    row = table.loc[selected]
    if mode == 'Jedzenie':
        current_key = tuple(row[k] for k in KEY)
        while history and history[-1] == current_key:
            history = history[:-1]
    if mode == 'Kontakt z paśnikiem' and row['frame'] not in frames:
        st.info('Ta klatka nie należy do wybranego zbioru. Jej wcześniejsza decyzja jest zachowana w arkuszu.')
        return
    if mode == 'Jedzenie':
        case = cases[tuple(row[k] for k in KEY)]
        frame = read_frame(case)
        pigs = case.get('frame_pigs', [dict(id=case['pig_id'], bbox=case['pig'])])
        feeders = case.get('frame_feeders', [dict(id=case['feeder_id'], bbox=case['feeder'])])
        target = case['pig']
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
    canvas = draw_objects(frame, pigs, feeders)
    if target:
        left, top, right, bottom = map(round, target)
        cv2.rectangle(canvas, (left, top), (right, bottom), (0, 255, 255), 4)
    st.image(Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)),
             caption='Wszystkie dostępne ramki; żółty prostokąt wskazuje ocenianą świnię.', width='stretch')
    if mode == 'Jedzenie':
        fx, fy, fr, fb = case['feeder']
        margin = max(fr - fx, fb - fy) * 0.85
        height, width = canvas.shape[:2]
        x = max(0, int(min(fx - margin, left - 4)))
        y = max(0, int(min(fy - margin, top - 4)))
        r = min(width, round(max(fr + margin, right + 5)))
        b = min(height, round(max(fb + margin, bottom + 5)))
        overview, detail = st.columns(2)
        overview.image(canvas[y:b, x:r], channels='BGR', caption='Cały paśnik i świnie wokół', width='stretch')
        detail.image(crops(frame, target, case['feeder'])['pig_feeder'], channels='BGR',
                     caption='pig_feeder', width='stretch')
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
                        format_func=labels.get, horizontal=True, key=f'decision:{path}:{selected}:{manifest_hash}:{current}:{row.get("image_sha256")}:{row.get("label_sha256")}')
    def approve(label):
        updates = (dict(label=label, approved='true', status='reviewed') if mode == 'Jedzenie'
                   else dict(at_feeder=label, status='reviewed' if label else 'new'))
        try:
            save_decision(path, original, table, selected, updates, lock, manifest=manifest, manifest_hash=manifest_hash)
        except (ValueError, OSError) as exc:
            st.session_state['annotation_error'] = str(exc)
            return
        if mode == 'Jedzenie':
            st.session_state[history_key] = history + [current_key]
            st.session_state.pop(revisit_key, None)
        st.session_state[cursor_key] = position if status_filter in ('Do oznaczenia', 'Wymagające sprawdzenia') else min(position + 1, len(available) - 1)

    if mode == 'Jedzenie':
        yes, no = st.columns(2)
        button_key = f'{cursor_key}:{selected}:{revision}:{manifest_hash}'
        yes.button('Je', shortcut='J', key=f'yes:{button_key}', disabled=not active.loc[selected],
                   on_click=approve, args=('eating',))
        no.button('Nie je', shortcut='N', key=f'no:{button_key}', disabled=not active.loc[selected],
                  on_click=approve, args=('not_eating',))
    previous, save, following = st.columns(3)
    if previous.button('← Poprzedni', disabled=position == 0 and not history):
        if history:
            go_back()
        st.session_state.pop(revisit_key, None)
        st.session_state[cursor_key] = position - 1
        st.rerun()
    if following.button('Pomiń / następny →', disabled=position == len(available) - 1):
        if mode == 'Jedzenie':
            st.session_state[history_key] = history + [current_key]
        st.session_state.pop(revisit_key, None)
        next_index = available[position + 1]
        filtered = table.index[choices[status_filter]].tolist()
        st.session_state[cursor_key] = filtered.index(next_index) if next_index in filtered else position + 1
        st.rerun()
    save.button('Zapisz i przejdź dalej', type='primary', disabled=decision is None or not active.loc[selected],
                on_click=approve, args=(decision,))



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
