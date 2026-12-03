"""Streamlit: ręczna ocena kontaktu i jedzenia z opcjonalną kontrolą klasyfikatora."""
from pathlib import Path
import json
from io import BytesIO
from streamlit import cache_data, cache_resource
from hashlib import sha256
from itertools import groupby
from threading import Lock

import cv2
import pandas as pd
from filelock import FileLock
from PIL import Image

from configs import settings
from services.contact import draw_objects
from services.contact_evaluation import contact_review_table, validation_frames
from services.eating import CLASSES, KEY, case_image, case_signature, crops, read_frame
from services.ml import annotation_classifiers, classifier_evaluations
from services.io import atomic_write, digest, write_json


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
        if path.read_bytes() != original or (manifest and file_digest(manifest, file_revision(manifest)) != manifest_hash):
            raise ValueError('Dane zmieniły się w drugim oknie. Odśwież stronę przed zapisem.')
        for column, value in updates.items():
            table.loc[index, column] = value
        atomic_write(path, table.fillna('').to_csv(index=False))


@cache_data(ttl=30, show_spinner=False)
def classifier_choices():
    return annotation_classifiers()


@cache_data(max_entries=8, show_spinner=False)
def file_digest(path, revision):
    return digest(path)


def file_revision(path):
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@cache_resource(max_entries=4, show_spinner=False)
def cached_frame(source, video, frame, image_sha256, frame_sha256, revision):
    return read_frame(dict(source=source, video=video, frame=frame,
                           image_sha256=image_sha256, frame_sha256=frame_sha256))


def annotation_frame(case):
    source = settings.ROOT / case['source']
    return cached_frame(str(source), case['video'], case['frame'], case.get('image_sha256'),
                        case.get('frame_sha256'), file_revision(source))


@cache_data(max_entries=64, show_spinner=False)
def case_previews(case, revision):
    frame = annotation_frame(case)
    pigs = case.get('frame_pigs', [dict(id=case['pig_id'], bbox=case['pig'])])
    feeders = case.get('frame_feeders', [dict(id=case['feeder_id'], bbox=case['feeder'])])
    canvas = draw_objects(frame, pigs, feeders)
    left, top, right, bottom = map(round, case['pig'])
    cv2.rectangle(canvas, (left, top), (right, bottom), (0, 255, 255), 4)
    fx, fy, fr, fb = case['feeder']
    margin = max(fr - fx, fb - fy) * 0.85
    height, width = canvas.shape[:2]
    x, y = max(0, int(min(fx-margin, left-4))), max(0, int(min(fy-margin, top-4)))
    r, b = min(width, round(max(fr+margin, right+5))), min(height, round(max(fb+margin, bottom+5)))
    detail = crops(frame, case['pig'], case['feeder'])['pig_feeder']
    previews = []
    for pixels, limit in [(canvas, 1920), (canvas[y:b, x:r], 1200), (detail, 800)]:
        image = Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB))
        image.thumbnail((limit, limit))
        buffer = BytesIO()
        image.save(buffer, format='JPEG', quality=90)
        previews.append(buffer.getvalue())
    return previews


def load_scores(path):
    return {tuple(key): scores for key, scores in json.loads(path.read_text())} if path.is_file() else {}


def save_scores(path, scores):
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + '.lock'):
        combined = load_scores(path)
        combined.update(scores)
        write_json(path, [[list(key), value] for key, value in combined.items()])


@cache_resource(max_entries=2, show_spinner=False)
def load_classifier(weights, checksum):
    from ultralytics import YOLO

    model = YOLO(weights)
    if model.task != 'classify' or set(model.names.values()) not in ({'0', '1'}, {'not_eating', 'eating'}):
        raise ValueError('Wybierz klasyfikator binarny je / nie je.')
    return model, Lock()


def predict_classifier(weights, checksum, images, imgsz):
    model, lock = load_classifier(weights, checksum)
    with lock:
        results = model.predict(images, imgsz=imgsz, device='cpu', save=False, verbose=False)
    names = {'0': 'not_eating', '1': 'eating', 'not_eating': 'not_eating', 'eating': 'eating'}
    return [{names[label]: float(result.probs.data[index]) for index, label in model.names.items()}
            for result in results]


def prepare_scores(cases, missing, model, checksum, scores, progress, cache):
    batch, images = [], []
    completed = 0

    def store_batch():
        nonlocal completed
        values = predict_classifier(str(model['run'] / 'weights/best.pt'), checksum, images,
                                    model['representation']['size'])
        scores.update(zip(batch, values, strict=True))
        save_scores(cache, scores)
        completed += len(batch)
        progress.progress(completed / len(missing), text=f'Przygotowywanie predykcji: {completed} / {len(missing)}')
        batch.clear()
        images.clear()

    for _, group in groupby(sorted(missing), key=lambda key: key[:2]):
        group = list(group)
        frame = annotation_frame(cases[group[0]])
        for key in group:
            images.append(case_image(frame, cases[key], **model['representation']))
            batch.append(key)
            if len(batch) == 16:
                store_batch()
    if batch:
        store_batch()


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
    guard_enabled = False
    guard_model = guard_checksum = guard_scores = None
    guard_threshold = 0.6
    ordering = 'Domyślna'
    orderings = {'Domyślna': None, 'Najpierw najbardziej prawdopodobne „Je”': 'eating',
                 'Najpierw najbardziej prawdopodobne „Nie je”': 'not_eating'}
    ranked_scores = {}
    score_cache = None
    if mode == 'Jedzenie':
        st.sidebar.divider()
        guard_enabled = st.sidebar.toggle('Sprawdzaj decyzje modelem', value=False, key='eating_guard_enabled')
        if guard_enabled:
            models = classifier_choices()
            if models:
                name = st.sidebar.selectbox('Model je / nie je', [item['name'] for item in models], key='eating_guard_model')
                guard_model = next(item for item in models if item['name'] == name)
                weights = guard_model['run'] / 'weights/best.pt'
                guard_checksum = file_digest(weights, file_revision(weights))
                evaluations = classifier_evaluations(guard_model['run'], guard_checksum)
                if evaluations:
                    st.sidebar.dataframe(pd.DataFrame([
                        {'Ocena': 'Test' if item['split'] == 'test' else 'Walidacja',
                         'Accuracy': f"{item['accuracy']:.2%}", 'Źródło': item['source']}
                        for item in evaluations]), hide_index=True, width='stretch')
                if not any(item['split'] == 'test' for item in evaluations):
                    st.sidebar.caption('Test: brak zapisanej oceny dla tych wag.')
                st.sidebar.caption('Dostępne są modele z zapisanym sposobem przygotowania wejścia.')
                ordering = st.sidebar.selectbox('Kolejność przypadków', list(orderings), key='eating_case_order')
                st.sidebar.caption('Najpierw przygotowywane są predykcje całej sesji. Później edytor korzysta z zapisanych wyników.')
                rank_identity = (str(path), manifest_hash, guard_checksum,
                                 json.dumps(guard_model['representation'], sort_keys=True))
                cache_key = sha256(json.dumps(rank_identity).encode()).hexdigest()
                score_cache = settings.ROOT / 'results/cache/eating/annotation_predictions' / (cache_key + '.json')
                ranking = st.session_state.get('eating_model_ranking')
                if not ranking or ranking['identity'] != rank_identity:
                    ranking = dict(identity=rank_identity, scores=load_scores(score_cache))
                    st.session_state['eating_model_ranking'] = ranking
                ranked_scores = ranking['scores']
            else:
                st.sidebar.error('Brak ukończonych klasyfikatorów z zapisanym sposobem przygotowania wejścia.')
            guard_threshold = st.sidebar.slider('Próg ostrzegania [%]', 0, 100, 60, key='eating_guard_threshold') / 100
            st.sidebar.caption('Model niczego nie zaznacza. Ostrzeżenie pojawia się przed zapisem oceny Je / Nie je.')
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
    cursor_key = f'cursor:{path}:{status_filter}:{ordering}:{guard_checksum if orderings[ordering] else ""}'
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

    revisit_index = None
    if mode == 'Jedzenie' and (revisit := st.session_state.get(revisit_key)):
        match = table.index[(table[list(KEY)] == list(revisit)).all(axis=1) & active]
        if len(match):
            available = sorted(set(available) | {match[0]})
            revisit_index = match[0]
    if not available:
        if history and st.button('← Poprzedni'):
            go_back()
        st.info('Brak przypadków w wybranym filtrze.')
        return
    if guard_enabled and guard_model:
        required = sorted(set(table.index[active]) | set(available))
        missing = [keys[index] for index in required if keys[index] not in ranked_scores]
        if missing:
            ranked_scores.update(load_scores(score_cache))
            missing = [key for key in missing if key not in ranked_scores]
        if missing:
            progress = st.progress(0.0, text='Przygotowywanie predykcji całej sesji…')
            try:
                prepare_scores(cases, missing, guard_model, guard_checksum, ranked_scores, progress, score_cache)
            except (OSError, ValueError, RuntimeError) as exc:
                st.error(f'Nie udało się przygotować predykcji: {exc}')
                return
            progress.empty()
    if orderings[ordering]:
        available.sort(key=lambda index: (-ranked_scores[keys[index]][orderings[ordering]], index))
    if revisit_index is not None:
        st.session_state[cursor_key] = available.index(revisit_index)
    position = min(st.session_state.get(cursor_key, 0), len(available) - 1)
    names = (table['frame_id' if mode == 'Jedzenie' else 'frame'] + ' · P' + table['pig_id']).to_dict()
    if orderings[ordering]:
        for index in available:
            names[index] += f' · {ranked_scores[keys[index]][orderings[ordering]]:.1%}'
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
        previews = case_previews(case, file_revision(settings.ROOT / case['source']))
        st.image(previews[0], caption='Wszystkie dostępne ramki; żółty prostokąt wskazuje ocenianą świnię.', width='stretch')
        overview, detail = st.columns(2)
        overview.image(previews[1], caption='Cały paśnik i świnie wokół', width='stretch')
        detail.image(previews[2], caption='pig_feeder', width='stretch')
        if guard_enabled and guard_model:
            guard_scores = ranked_scores[current_key]
            eating, not_eating = st.columns(2)
            eating.metric('Model: Je', f"{guard_scores['eating']:.1%}")
            not_eating.metric('Model: Nie je', f"{guard_scores['not_eating']:.1%}")
            st.caption('Wyniki modelu są podpowiedzią. Etykietę wybierasz i zatwierdzasz samodzielnie.')
    else:
        info = frames[row['frame']]
        frame = cv2.imread(str(info['image']))
        if frame is None:
            raise OSError(f"Nie można odczytać {info['image']}")
        pigs = [dict(id=i, bbox=box) for i, box in enumerate(info['boxes'], 1)]
        target = info['boxes'][int(row['pig_id']) - 1] if int(row['pig_id']) else None
        canvas = draw_objects(frame, pigs, [])
        if target:
            left, top, right, bottom = map(round, target)
            cv2.rectangle(canvas, (left, top), (right, bottom), (0, 255, 255), 4)
        st.image(Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)),
                 caption='Wszystkie dostępne ramki; żółty prostokąt wskazuje ocenianą świnię.', width='stretch')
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
    pending_key = 'eating_guard_pending'
    guard_context = (str(path), revision, manifest_hash, int(selected), guard_checksum, guard_threshold)
    pending = st.session_state.get(pending_key)
    if pending and (mode != 'Jedzenie' or not guard_enabled or pending['context'] != guard_context):
        st.session_state.pop(pending_key)
        st.info('Poprzednie ostrzeżenie anulowano po zmianie danych lub ustawień. Decyzja nie została zapisana.')
    guard_unavailable = guard_enabled and guard_scores is None

    def approve(label, confirmed=False):
        if not active.loc[selected] or label not in options:
            return
        if guard_unavailable:
            st.session_state['annotation_error'] = 'Brak podpowiedzi modelu. Wyłącz kontrolę lub wybierz działający model przed zapisem.'
            return
        if not confirmed and st.session_state.get(pending_key):
            return
        if guard_scores and label in ('eating', 'not_eating') and not confirmed:
            suggestion = max(guard_scores, key=guard_scores.get)
            if suggestion != label and guard_scores[suggestion] > guard_scores[label] and guard_scores[suggestion] >= guard_threshold:
                st.session_state[pending_key] = dict(context=guard_context, label=label, suggestion=suggestion,
                                                     confidence=guard_scores[suggestion])
                return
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
        yes.button('Je', shortcut='J', key=f'yes:{button_key}', disabled=not active.loc[selected] or guard_unavailable,
                   on_click=approve, args=('eating',))
        no.button('Nie je', shortcut='N', key=f'no:{button_key}', disabled=not active.loc[selected] or guard_unavailable,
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
        filtered = [index for index in available if choices[status_filter].loc[index]]
        st.session_state[cursor_key] = filtered.index(next_index) if next_index in filtered else position + 1
        st.rerun()
    save.button('Zapisz i przejdź dalej', type='primary', disabled=decision is None or not active.loc[selected] or guard_unavailable,
                on_click=approve, args=(decision,))

    if st.session_state.get(pending_key):
        @st.dialog('Model sugeruje inną ocenę', dismissible=False)
        def confirm_decision():
            pending = st.session_state[pending_key]
            st.warning(f"Twoja ocena: {labels[pending['label']]}. Model: {labels[pending['suggestion']]} "
                       f"({pending['confidence']:.1%}); próg ostrzegania: {guard_threshold:.0%}.")
            keep, change = st.columns(2)
            chosen = None
            if keep.button(f"Zachowaj moją ocenę: {labels[pending['label']]}", key='guard_keep'):
                chosen = pending['label']
            if change.button(f"Zmień i zapisz: {labels[pending['suggestion']]}", key='guard_change'):
                chosen = pending['suggestion']
            if chosen:
                approve(chosen, confirmed=True)
                st.session_state.pop(pending_key, None)
                st.rerun()

        confirm_decision()

    if mode == 'Jedzenie' and not st.session_state.get(pending_key):
        for index in available[position+1:position+3]:
            next_case = cases[keys[index]]
            try:
                case_previews(next_case, file_revision(settings.ROOT / next_case['source']))
            except (OSError, ValueError) as exc:
                st.warning(f"Nie udało się przygotować kolejnego zdjęcia {next_case['frame_id']}: {exc}")
                break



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
