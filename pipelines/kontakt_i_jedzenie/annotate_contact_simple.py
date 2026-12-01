import argparse
import random
import sys
from collections import defaultdict, deque
from pathlib import Path

import pandas as pd
from filelock import FileLock
from PIL import Image

for parent in Path(__file__).resolve().parents:
    if (parent / "configs/settings.py").is_file():
        sys.path.insert(0, str(parent))
        break

from configs.settings import ROOT
from services.contact_evaluation import (
    validation_frames, contact_review_table, manual_reviews, check_model_split,
)
from services.feeder import manual_layout
from services.io import atomic_write, digest
from services.recordings import read_registry

TRAINING = ROOT / 'results/training'


def available_models():
    return sorted(p.name for p in TRAINING.iterdir()
                  if (p / 'weights/best.pt').is_file()) if TRAINING.is_dir() else []


def sample_names(names, limit=25, seed=42):
    if limit < 1:
        raise ValueError('LIMIT musi być większy od zera.')
    rng = random.Random(seed)
    groups = defaultdict(list)
    for name in sorted(names):
        groups[name.split('_F')[0]].append(name)
    order = sorted(groups)
    rng.shuffle(order)
    for group in groups.values():
        rng.shuffle(group)
    queues = [deque(groups[rec]) for rec in order]
    selected = []
    while queues and len(selected) < limit:
        queue = queues.pop(0)
        selected.append(queue.popleft())
        if queue:
            queues.append(queue)
    return sorted(selected)


def select_frames(name, part='val', limit=25, seed=42, recordings=()):
    if name not in available_models():
        raise ValueError(f'Nieznany model: {name}')
    if part not in ('val', 'test'):
        raise ValueError('PART musi być val albo test.')
    run = TRAINING / name
    all_frames = validation_frames(run, part)
    eligible, feeders, errors, verified = {}, {}, {}, {}
    failed_recordings = {}
    for frame, info in all_frames.items():
        rec = frame.split('_F')[0]
        if recordings and rec not in recordings:
            continue
        if rec in failed_recordings:
            errors[frame] = failed_recordings[rec]
            continue
        try:
            source = info['image'].resolve()
            with Image.open(source) as photo:
                boxes = manual_layout(source, photo.size, verified=verified)(0)
            if not boxes:
                errors[frame] = 'Brak widocznej, oznaczonej ramki paśnika.'
                continue
        except (OSError, ValueError, KeyError) as exc:
            errors[frame] = str(exc)
            if isinstance(exc, FileNotFoundError) and Path(exc.filename or '').name in ('classes.txt', 'reference.json'):
                failed_recordings[rec] = str(exc)
            continue
        eligible[frame] = info
        feeders[frame] = boxes
    names = sample_names(eligible, limit, seed)
    frames = {n: eligible[n] for n in names}
    if names:
        check_model_split(run, {n.split('_F')[0] for n in names}, read_registry(), part)
    return all_frames, frames, {n: feeders[n] for n in names}, errors, len(eligible)


def review_path(name, part):
    return ROOT / 'results/pig_feeder_contact/annotations' / f'{name}_{part}.csv'


def parse_ids(text, count):
    text = text.strip().lower()
    if text in ('', '0'):
        return set()
    try:
        ids = {int(word.removeprefix('p')) for word in text.replace(',', ' ').replace(';', ' ').split()}
    except ValueError as exc:
        raise ValueError('Wpisz numery, np. 2 5 12, lub 0.') from exc
    if not ids or not ids <= set(range(1, count + 1)):
        raise ValueError(f'Dozwolone numery: 1–{count}; 0 = żadna.')
    return ids


def save_review(path, name, info, selected):
    ids = set(range(1, len(info['boxes']) + 1))
    if not selected <= ids:
        raise ValueError('Nieprawidłowy numer świni.')
    image = Path(info['image'])
    label = image.parents[2] / 'labels' / image.parent.name / image.with_suffix('.txt').name
    if digest(image) != info['image_hash'] or digest(label) != info['label_hash']:
        raise ValueError('Zdjęcie lub ramki zmieniły się od rozpoczęcia oznaczania.')
    with FileLock(str(path) + '.lock'):
        table = pd.read_csv(path, dtype=str, keep_default_na=False)
        mask = (table['frame'] == name) & (table['active'] == 'true')
        current = table.loc[mask]
        if (set(current['pig_id'].astype(int)) != (ids or {0})
                or not current['image_sha256'].eq(info['image_hash']).all()
                or not current['label_sha256'].eq(info['label_hash']).all()):
            raise ValueError('Ramki zmieniły się. Uruchom oznaczanie ponownie.')
        table.loc[mask, 'at_feeder'] = current['pig_id'].astype(int).map(
            lambda i: 'true' if i in selected else 'false')
        table.loc[mask, 'status'] = 'reviewed'
        atomic_write(path, table.to_csv(index=False))


def annotate(root, name, part, all_frames, frames, feeders):
    import tkinter as tk
    from tkinter import ttk, messagebox
    from PIL import ImageTk

    path = review_path(name, part)
    contact_review_table(path, all_frames)
    reviewed = manual_reviews(path, all_frames)
    names = list(frames)
    index = next((i for i, n in enumerate(names) if n not in reviewed), 0)
    selected = set()
    photo = None
    scaled = None
    transform = (1, 0, 0)
    dirty = False
    last_hit = None

    root.title('Oznaczanie kontaktu z paśnikiem')
    root.geometry(f'{min(1250, root.winfo_screenwidth()-60)}x{min(850, root.winfo_screenheight()-80)}')
    root.minsize(620, 400)
    header = ttk.Label(root, font=('TkDefaultFont', 14, 'bold'))
    header.pack(pady=(8, 2))
    ttk.Label(root, text='Kliknij ramkę lub wpisz numery. Zielone = przy paśniku, pozostałe = nie (po zapisaniu).').pack()
    ttk.Label(root, text='Żółta ramka = paśnik. Przy nakładających się ramkach klikaj w tym samym miejscu, aby zmienić wybraną świnię.').pack()
    canvas = tk.Canvas(root, background='#151515', highlightthickness=0)
    canvas.pack(fill='both', expand=True, padx=8, pady=5)
    controls = ttk.Frame(root, padding=(8, 4))
    controls.pack(fill='x')
    ttk.Label(controls, text='Numery przy paśniku:').pack(side='left')
    entry = ttk.Entry(controls, width=35)
    entry.pack(side='left', padx=5)
    status = ttk.Label(root, padding=(8, 3))
    status.pack(fill='x')
    buttons = ttk.Frame(root, padding=(8, 4))
    buttons.pack(fill='x')

    def set_entry():
        entry.delete(0, 'end')
        entry.insert(0, ' '.join(map(str, sorted(selected))) if selected else '0')

    def redraw(event=None):
        nonlocal scaled, transform
        if photo is None:
            return
        w, h = max(canvas.winfo_width(), 10), max(canvas.winfo_height(), 10)
        scale = min(w / photo.width, h / photo.height)
        iw, ih = max(1, round(photo.width * scale)), max(1, round(photo.height * scale))
        ox, oy = (w - iw) / 2, (h - ih) / 2
        transform = (scale, ox, oy)
        scaled = ImageTk.PhotoImage(photo.resize((iw, ih), Image.Resampling.LANCZOS))
        canvas.delete('all')
        canvas.create_image(ox, oy, image=scaled, anchor='nw')
        current = names[index]
        def coords(box):
            x1, y1, x2, y2 = box
            return x1*scale+ox, y1*scale+oy, x2*scale+ox, y2*scale+oy
        for feeder in feeders[current]:
            x1, y1, x2, y2 = coords(feeder['bbox'])
            canvas.create_rectangle(x1, y1, x2, y2, outline='#ffd43b', width=3)
            canvas.create_text(x1+3, y1+3, anchor='nw', text='PAS', fill='#ffd43b', font=('TkDefaultFont', 11, 'bold'))
        boxes = frames[current]['boxes']
        for i in sorted(range(1, len(boxes)+1), key=lambda k: k in selected):
            x1, y1, x2, y2 = coords(boxes[i-1])
            color = '#40e080' if i in selected else '#ff6868'
            canvas.create_rectangle(x1, y1, x2, y2, outline=color, width=3 if i in selected else 2)
            label = f'P{i}'
            canvas.create_rectangle(x1, y1, x1 + 9*len(label)+5, y1+16, fill='#151515', outline='')
            canvas.create_text(x1+2, y1+1, text=label, anchor='nw', fill=color, font=('TkDefaultFont', 10, 'bold'))
        count = sum(n in reviewed for n in names)
        header.configure(text=f'{index+1}/{len(names)}  |  {current}  |  Zapisane: {count}/{len(names)}')
        state = 'Niezapisane zmiany' if dirty else ('Zapisana ocena' if current in reviewed else 'Nieocenione')
        status.configure(text=f'{state}  |  Przy paśniku: {len(selected)} / {len(boxes)}  |  Zapisz, aby potwierdzić wszystkie decyzje.')

    def load(i):
        nonlocal index, selected, photo, dirty, last_hit
        index = i
        current = names[index]
        with Image.open(frames[current]['image']) as source:
            photo = source.convert('RGB')
        selected = {k for k, yes in enumerate(reviewed.get(current, []), 1) if yes}
        dirty = False
        last_hit = None
        set_entry()
        redraw()

    def apply(event=None):
        nonlocal selected, dirty
        try:
            new = parse_ids(entry.get(), len(frames[names[index]]['boxes']))
        except ValueError as exc:
            messagebox.showerror('Niepoprawne numery', str(exc), parent=root)
            return False
        if new != selected:
            selected = new
            dirty = True
        set_entry()
        redraw()
        return True

    def click(event):
        nonlocal dirty, last_hit
        if not apply():
            return
        scale, ox, oy = transform
        x, y = (event.x-ox)/scale, (event.y-oy)/scale
        hits = []
        for i, (x1, y1, x2, y2) in enumerate(frames[names[index]]['boxes'], 1):
            if x1 <= x <= x2 and y1 <= y <= y2:
                hits.append(((x2-x1)*(y2-y1), i))
        if not hits:
            return
        options = tuple(i for _, i in sorted(hits))
        pos = 0
        if last_hit and last_hit[0] == options and abs(last_hit[1]-event.x) <= 5 and abs(last_hit[2]-event.y) <= 5:
            pos = (last_hit[3]+1) % len(options)
        last_hit = (options, event.x, event.y, pos)
        pig = options[pos]
        selected.symmetric_difference_update({pig})
        dirty = True
        set_entry()
        redraw()

    def clear():
        nonlocal dirty
        selected.clear()
        dirty = True
        set_entry()
        redraw()

    def save_next():
        nonlocal dirty
        if not apply():
            return
        current = names[index]
        try:
            save_review(path, current, frames[current], selected)
        except (OSError, ValueError, KeyError) as exc:
            messagebox.showerror('Nie zapisano', str(exc), parent=root)
            return
        reviewed[current] = [i in selected for i in range(1, len(frames[current]['boxes'])+1)]
        dirty = False
        if index+1 < len(names):
            load(index+1)
        else:
            redraw()
            messagebox.showinfo('Zapisano', 'Ostatnie zdjęcie zapisane. Możesz wrócić do poprzednich lub zamknąć okno.', parent=root)

    def discard_ok():
        if not apply():
            return False
        return not dirty or messagebox.askyesno('Niezapisane zmiany', 'Pominąć niezapisane zmiany?', parent=root)

    def move(step):
        if 0 <= index+step < len(names) and discard_ok():
            load(index+step)

    def close():
        if discard_ok():
            root.destroy()

    ttk.Button(controls, text='Zastosuj numery', command=apply).pack(side='left')
    ttk.Button(controls, text='Żadna', command=clear).pack(side='left', padx=5)
    ttk.Button(buttons, text='Poprzednie', command=lambda: move(-1)).pack(side='left')
    ttk.Button(buttons, text='Pomiń / następne', command=lambda: move(1)).pack(side='left', padx=5)
    ttk.Button(buttons, text='Zapisz i następne', command=save_next).pack(side='left', padx=10)
    ttk.Button(buttons, text='Zakończ', command=close).pack(side='right')
    entry.bind('<Return>', lambda event: (apply(), 'break')[1])
    canvas.bind('<Button-1>', click)
    canvas.bind('<Configure>', redraw)
    root.protocol('WM_DELETE_WINDOW', close)
    load(index)
    root.mainloop()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model')
    parser.add_argument('--part', choices=['val', 'test'], default='val')
    parser.add_argument('--limit', type=int, default=25)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--recordings', nargs='*', default=[])
    args = parser.parse_args()
    import tkinter as tk
    from tkinter import simpledialog, messagebox
    root = tk.Tk()
    root.withdraw()
    try:
        name = args.model
        if name is None:
            models = available_models()
            if not models:
                raise ValueError('Brak modeli z best.pt.')
            name = simpledialog.askstring('Wybierz model', 'Wpisz nazwę modelu:\n' + '\n'.join(models), parent=root)
            if not name:
                root.destroy()
                return
        all_frames, frames, feeders, errors, total = select_frames(name, args.part, args.limit, args.seed, args.recordings)
        if not frames:
            detail = next(iter(errors.values()), 'Brak zdjęć w wybranej części.')
            raise ValueError(f'Brak zdjęć z poprawnymi oznaczeniami paśnika w {args.part}.\n{detail}')
        print(f'Wybrano {len(frames)} / {total} dostępnych zdjęć. Pominięto {len(errors)} z błędami adnotacji.')
        root.deiconify()
        annotate(root, name, args.part, all_frames, frames, feeders)
    except Exception as exc:
        messagebox.showerror('Błąd', str(exc), parent=root)
        root.destroy()
        raise


if __name__ == '__main__':
    main()
