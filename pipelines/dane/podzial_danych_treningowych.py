"""Nazwane, wersjonowane zbiory. Run w PyCharm lub python pipelines/dane/podzial_danych_treningowych.py."""


BOARD_CSS = """
.board { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:12px; font-family:inherit; }
.lane { background:var(--st-secondary-background-color,#f5f6f8); border:1px solid #80808035;
        border-radius:12px; padding:12px; min-height:240px; max-height:650px; overflow-y:auto; }
.lane h3 { margin:0 0 12px; font-size:16px; position:sticky; top:0; padding:8px 0;
           background:var(--st-secondary-background-color,#f5f6f8); z-index:1; }
.lane.over { outline:2px solid #578cff; }
.card { background:var(--st-background-color,#fff); color:var(--st-text-color,#202124);
        border:1px solid #80808040; border-left:4px solid #82b7ff; border-radius:8px;
        padding:11px; margin:0 0 9px; cursor:grab; overflow-wrap:anywhere; }
.card.dark { border-left-color:#a88ad4; }
.card:focus { outline:2px solid #578cff; }
.card small { display:block; opacity:.75; font-size:12px; margin-top:5px; }
.card strong { font-size:14px; }
.card[draggable=false] { cursor:default; }
.hint { font-size:12px; opacity:.65; padding:7px 0; }
@media(max-width:850px) { .board { grid-template-columns:repeat(2,minmax(0,1fr)); } }
"""

BOARD_JS = """
export default function({parentElement, data, setTriggerValue}) {
  const root = parentElement.querySelector('.board');
  root.replaceChildren();
  const lanes = data.purpose === 'training'
    ? [['pomiń','Poza zbiorem'],['train','Trening'],['val','Walidacja'],['test','Test']]
    : [['pomiń','Poza zbiorem'],['val','Walidacja'],['test','Test']];
  if (lanes.length === 3) root.style.gridTemplateColumns = 'repeat(3,minmax(0,1fr))';
  function move(id, target) {
    if (!data.readOnly) setTriggerValue('move', {id, target});
  }
  for (const [part,title] of lanes) {
    const lane = document.createElement('section');
    lane.className = 'lane'; lane.dataset.part = part;
    lane.setAttribute('aria-label',title);
    const header = document.createElement('h3');
    const items = data.rows.filter(row => row.assignment === part);
    header.textContent = `${title} · ${items.length}`;
    lane.append(header);
    lane.ondragover = event => { if (!data.readOnly) { event.preventDefault(); lane.classList.add('over'); } };
    lane.ondragleave = () => lane.classList.remove('over');
    lane.ondrop = event => {
      event.preventDefault(); lane.classList.remove('over');
      const id = event.dataTransfer.getData('text/plain');
      if (data.rows.some(row => row.id === id)) move(id,part);
    };
    if (!items.length) {
      const hint = document.createElement('div'); hint.className='hint';
      hint.textContent = data.readOnly ? 'Brak nagrań' : 'Przeciągnij tutaj nagranie'; lane.append(hint);
    }
    for (const row of items) {
      const card = document.createElement('div');
      card.className = `card ${row.dark ? 'dark' : ''}`;
      card.draggable = !data.readOnly; card.tabIndex=0; card.dataset.id=row.id;
      card.setAttribute('aria-label',`${row.id}, ${row.filename}, ${title}`);
      card.title='Przeciągnij do innej kolumny. Klawiatura: Alt + strzałka w lewo lub prawo.';
      const strong = document.createElement('strong'); strong.textContent=row.id; card.append(strong);
      for (const text of [row.filename, `${row.location} · ${row.dark ? 'słabe' : 'dobre'} światło`,
                          `W wersji: ${row.saved} klatek · etykiety teraz: ${row.current}`]) {
        const line = document.createElement('small'); line.textContent=text; card.append(line);
      }
      card.ondragstart = event => {event.dataTransfer.setData('text/plain',row.id);event.dataTransfer.effectAllowed='move';};
      card.onkeydown = event => {
        if (event.altKey && ['ArrowLeft','ArrowRight'].includes(event.key)) {
          event.preventDefault();
          const index = lanes.findIndex(lane => lane[0] === part) + (event.key === 'ArrowRight' ? 1 : -1);
          if (lanes[index]) move(row.id, lanes[index][0]);
        }
      };
      lane.append(card);
    }
    root.append(lane);
  }
}
"""


def render_split():
    from pathlib import Path
    import hashlib
    import json
    import streamlit as st
    from streamlit.components.v2 import component

    from services.datasets import (SPLIT_LABELS, dataset_catalog, load_dataset,
                                   pen_key, recording_lighting, save_dataset, suggest_additions)
    from services.experiments import dataset_experiments
    from services.frames import extraction_folder
    from services.recordings import read_registry

    st.set_page_config(page_title='Zbiory i eksperymenty', layout='wide')
    st.title('Zbiory i eksperymenty')
    st.caption('Przeciągaj nagrania między kolumnami. Pracujesz na szkicu — zapis wymaga osobnego potwierdzenia.')
    try:
        records = read_registry()
        catalog = dataset_catalog()
        if not records:
            st.info('Najpierw dodaj nagrania w narzędziu metadanych.')
            return
        if 'dataset_notice' in st.session_state:
            st.success(st.session_state.pop('dataset_notice'))
        selection = st.selectbox('Zbiór', [*catalog, '＋ Nowy zbiór'])
        is_new = selection == '＋ Nowy zbiór'
        if is_new:
            name = st.text_input('Nazwa nowego zbioru').strip()
            purpose = st.selectbox('Przeznaczenie', ['training', 'evaluation'],
                                   format_func=lambda p: {'training': 'Trening, walidacja i test',
                                                          'evaluation': 'Tylko ocena / test'}[p])
            lighting = st.selectbox('Oświetlenie', ['all', 'bright', 'dark'],
                                    format_func=lambda v: {'all': 'Jasne i ciemne', 'bright': 'Dobre', 'dark': 'Słabe'}[v])
            selected_version = 0
            dataset = dict(name=name, version=0, purpose=purpose, lighting=lighting,
                           targets=dict(train=70, val=15, test=15) if purpose == 'training' else dict(train=0, val=0, test=100),
                           recordings={p: [] for p in SPLIT_LABELS}, samples={})
        else:
            name = selection
            selected_version = st.selectbox('Wersja zbioru', list(range(len(catalog[name]), 0, -1)))
            dataset = load_dataset(name, selected_version)
            purpose, lighting = dataset['purpose'], dataset['lighting']
            st.caption(f'Zapisano: {dataset["created_at"][:19].replace("T", " ")} UTC · '
                       f'{sum(map(len, dataset["samples"].values()))} zapisanych klatek świń')
        historical = not is_new and selected_version != len(catalog[name])
        if historical:
            st.info('Przeglądasz poprzednią wersję. Aby edytować zbiór, wybierz najnowszą wersję.')
        editor_id = (selection, selected_version, name, purpose, lighting)
        if st.session_state.get('dataset_editor_id') != editor_id:
            st.session_state.dataset_editor_id = editor_id
            st.session_state.dataset_draft = dataset['recordings']
            st.session_state.dataset_editor_version = st.session_state.get('dataset_editor_version', 0) + 1
        if st.button('Odśwież metadane i odrzuć niezapisane zmiany'):
            del st.session_state.dataset_editor_id
            st.rerun()
        st.subheader('Docelowe udziały nagrań')
        targets = {}
        for column, (part, label) in zip(st.columns(3), SPLIT_LABELS.items()):
            targets[part] = column.number_input(f'{label} — cel %', min_value=0, max_value=100,
                                                value=dataset['targets'][part], step=1,
                                                disabled=historical or (purpose == 'evaluation' and part == 'train'),
                                                key=f'target_{editor_id}_{st.session_state.dataset_editor_version}_{part}')
        indicators = st.columns(3)
        st.caption('Odchylenie: zielony do 5 punktów procentowych, pomarańczowy do 10, czerwony powyżej 10. '
                   'Zmiana celu nie przenosi nagrań. Oświetlenie jest odczytywane z opisu metadanych.')
        recordings_tab, experiments_tab = st.tabs(['Nagrania', 'Eksperymenty'])
        with recordings_tab:
            assignments = {i: p for p, ids in st.session_state.dataset_draft.items() for i in ids}
            rows = []
            for ident, record in sorted(records.items()):
                if lighting != 'all' and recording_lighting(record) != lighting and ident not in assignments:
                    continue
                folder = extraction_folder(ident)
                rows.append({'ID': ident, 'Plik': Path(record.get('filepath') or ident).name,
                             'Budynek': record.get('building'), 'Kojec': record.get('pen'),
                             'Oświetlenie': 'słabe' if recording_lighting(record) == 'dark' else 'dobre',
                             'Zapisane klatki': len(dataset['samples'].get(ident, [])),
                             'Etykiety świń teraz': len(list((folder / 'labels').glob('*.txt'))),
                             'Etykiety paśnika teraz': len(list((folder / 'feeder/labels').glob('*.txt'))),
                             'Przydział': assignments.get(ident, 'pomiń')})
            board = component('recording_board', html='<div class="board"></div>', css=BOARD_CSS, js=BOARD_JS)
            card_rows = [dict(id=row['ID'], filename=row['Plik'], location=f"{row['Budynek']} / kojec {row['Kojec']}",
                              dark=row['Oświetlenie'] == 'słabe', saved=row['Zapisane klatki'],
                              current=row['Etykiety świń teraz'], assignment=row['Przydział']) for row in rows]
            action = board(data=dict(rows=card_rows, purpose=purpose, readOnly=historical),
                           key=f'board_{st.session_state.dataset_editor_version}',
                           on_move_change=lambda: None)
            split = {p: list(ids) for p, ids in st.session_state.dataset_draft.items()}
            if action.move is not None and not historical:
                ident, target = action.move['id'], action.move['target']
                allowed = ['pomiń', 'val', 'test'] + (['train'] if purpose == 'training' else [])
                if ident not in {row['ID'] for row in rows} or target not in allowed:
                    raise ValueError('Nieprawidłowe przeniesienie nagrania.')
                known = {i for ids in split.values() for i in ids}
                moving = {i for i in known | {ident} if pen_key(i, records) == pen_key(ident, records)}
                split = {p: sorted(set(ids) - moving) for p, ids in split.items()}
                if target != 'pomiń':
                    split[target] = sorted(set(split[target]) | moving)
                st.session_state.dataset_draft = split
                st.rerun()
            st.caption('Przenoszony jest cały kojec spośród nagrań już w zbiorze. '
                       'Możesz też użyć Alt + strzałka w lewo/prawo na zaznaczonym kafelku.')
            total = sum(map(len, split.values()))
            for column, (part, label) in zip(indicators, SPLIT_LABELS.items()):
                share = 100 * len(split[part]) / total if total else 0
                difference = abs(share - targets[part])
                show = column.success if difference <= 5 else column.warning if difference <= 10 else column.error
                show(f'{label}: {share:.1f}% / cel {targets[part]}% · {len(split[part])} nagrań')
            if not historical:
                candidates = [row['ID'] for row in rows if row['Przydział'] == 'pomiń']
                additions = st.multiselect('Dodaj nagrania — propozycja przydziału tylko dla zaznaczonych', candidates,
                                           key=f'additions_{editor_id}')
                if st.button('Zaproponuj przydział nowych nagrań', disabled=not additions):
                    if sum(targets.values()) != 100:
                        raise ValueError('Docelowe udziały muszą sumować się do 100%.')
                    draft = dict(dataset, recordings=split, targets=targets)
                    st.session_state.dataset_draft = suggest_additions(draft, additions)
                    st.session_state.dataset_editor_version += 1
                    st.rerun()
                st.caption('Całe kojce muszą zostać w jednej części zbioru. Samodzielny test nie może trafić '
                           'do treningu ani walidacji innych zbiorów. Zapis utrwala także bieżące etykiety; '
                           'po ich uzupełnieniu zapisz kolejną wersję. Nagrania bez etykiet blokują użycie tej wersji w treningu.')
                old = {i: p for p, ids in dataset['recordings'].items() for i in ids}
                new = {i: p for p, ids in split.items() for i in ids}
                changes = [{'Nagranie': i, 'Było': old.get(i, 'poza zbiorem'), 'Będzie': new.get(i, 'poza zbiorem')}
                           for i in sorted(old.keys() | new.keys()) if old.get(i) != new.get(i)]
                fingerprint = hashlib.sha256(json.dumps([name, selected_version, split, targets], sort_keys=True).encode()).hexdigest()
                if st.button('Przejrzyj zmiany przed zapisem', disabled=not name):
                    st.session_state.dataset_review = fingerprint
                if st.session_state.get('dataset_review') == fingerprint:
                    st.subheader('Podsumowanie do zatwierdzenia')
                    if changes:
                        st.dataframe(changes, hide_index=True, width='stretch')
                    else:
                        st.info('Przypisania bez zmian. Zapis utrwali aktualne etykiety i docelowe procenty jako nową wersję.')
                    st.write(f"Cele: trening {targets['train']}%, walidacja {targets['val']}%, test {targets['test']}%.")
                    confirmed = st.checkbox('Sprawdziłem skład i chcę zapisać nową wersję', key=f'confirm_{fingerprint}')
                    if st.button(f'Zapisz {name} — wersja {selected_version + 1}', type='primary', disabled=not confirmed):
                        with st.spinner('Zapisywanie składu i etykiet…'):
                            saved = save_dataset(name, split, targets, lighting=lighting, purpose=purpose,
                                                 expected_version=selected_version)
                        st.session_state.dataset_notice = f'Zapisano {name}, wersja {saved["version"]}. Wybierz ją w notebooku.'
                        del st.session_state.dataset_editor_id
                        st.session_state.pop('dataset_review', None)
                        st.rerun()
        with experiments_tab:
            if is_new:
                st.info('Najpierw zapisz zbiór.')
            else:
                all_versions = st.checkbox('Pokaż wyniki wszystkich wersji tego zbioru', value=False)
                rows = dataset_experiments(name, None if all_versions else selected_version)
                if rows:
                    columns = ['Model', 'Typ', 'Część', 'Wersja zbioru', 'Precision', 'Recall', 'mAP50', 'mAP50–95']
                    summary = [{key: (f'{row[key]:.2%}' if key in ('Precision', 'Recall', 'mAP50', 'mAP50–95')
                                      and isinstance(row.get(key), (int, float)) else row.get(key, '—'))
                                for key in columns} for row in rows]
                    st.dataframe(summary, hide_index=True, width='stretch')
                    with st.expander('Szczegóły i lokalizacje wyników'):
                        st.dataframe(rows, hide_index=True, width='stretch')
                    st.caption('Porównuj wyniki na tej samej wersji zbioru i tej samej części val/test.')
                else:
                    st.info('Brak zapisanych wyników dla tego zbioru. W notebooku wybierz nazwę modelu i zbioru, '
                            'wykonaj ocenę i zapisz wynik. Historycznych metryk nie przepisujemy na nowe dane.')
                st.code(f"DATASET_NAME = {name!r}\nDATASET_VERSION = {selected_version}", language='python')
    except (OSError, ValueError, KeyError) as exc:
        st.error(str(exc))


if __name__ == '__main__':
    import importlib.util
    from pathlib import Path
    import subprocess
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    if importlib.util.find_spec('streamlit') is None:
        raise SystemExit('Brak Streamlit. W katalogu projektu uruchom: python -m pip install -e .')
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    if get_script_run_ctx(suppress_warning=True) is None:
        raise SystemExit(subprocess.call([
            sys.executable, '-m', 'streamlit', 'run', str(Path(__file__).resolve()), *sys.argv[1:]
        ]))
    render_split()
