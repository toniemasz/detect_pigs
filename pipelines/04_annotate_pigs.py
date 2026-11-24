"""Wybierz nagranie i model YOLO, aby opisać klatki bez adnotacji świń."""
import tkinter as tk
import argparse
import json
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.widgets import RectangleSelector

from configs import settings
from services.exports import completed_recordings
from services.pig_review import Box, MIN_CONFIDENCE, PigReview, mark_reviewed, read_photo, unannotated_frames
from services.io import digest
from services.recordings import read_registry
from services.video import load_pig_model


class RecordingDialog(simpledialog.Dialog):
    def __init__(self, parent, ids):
        self.ids = ids
        super().__init__(parent, title='Wybierz nagranie do adnotacji')

    def body(self, master):
        records = read_registry()
        names = []
        for ident in self.ids:
            path = records[ident].get('filepath')
            names.append(f'{ident} — {Path(path).name}' if path else ident)
        self.choice = ttk.Combobox(master, values=names, state='readonly', width=52)
        self.choice.pack(padx=8, pady=8)
        self.choice.current(0)
        return self.choice

    def apply(self):
        self.result = self.ids[self.choice.current()]


class ReviewWindow:
    def __init__(self, root, model, images, *, audit_path=None):
        self.root = root
        self.model = model
        self.audit_path = audit_path
        self.audit = json.loads(audit_path.read_text()) if audit_path else None
        self.audit_entries = ({settings.ROOT / row['image']: row for row in self.audit['entries']}
                              if self.audit else {})
        self.hashes = images
        self.paths = list(images)
        self.reviews = {}
        self.index = 0
        self.selected = None
        self.selector = None
        self.mode = 'view'
        self.patches = []
        root.title('Weryfikacja detekcji świń')

        self.heading = ttk.Label(root, padding=6)
        self.heading.pack(anchor='w')
        body = ttk.Frame(root)
        body.pack(fill='both', expand=True)
        figure = Figure(figsize=(9, 6))
        self.axes = figure.add_axes((0, 0, 1, 1))
        self.canvas = FigureCanvasTkAgg(figure, master=body)
        side = ttk.Frame(body, padding=6)
        side.pack(side='right', fill='y')
        self.canvas.get_tk_widget().pack(side='left', fill='both', expand=True)
        self.canvas.mpl_connect('button_press_event', self.pick)
        ttk.Label(side, text='Ramki świń').pack(anchor='w')
        self.hide_accepted = tk.BooleanVar(value=False)
        if self.audit is None:
            ttk.Checkbutton(side, text='Ukryj zaakceptowane', variable=self.hide_accepted,
                            command=self.render).pack(anchor='w')
        else:
            ttk.Label(side, text='Zielone: oznaczenia\nNiebieskie: propozycje\nŻółta: wybrana ramka').pack(anchor='w')
        self.listbox = tk.Listbox(side, width=28, exportselection=False)
        self.listbox.pack(fill='both', expand=True)
        self.listbox.bind('<<ListboxSelect>>', self.list_select)
        for label, command in [('Akceptuj [Enter]', self.accept), ('Odrzuć [D]', self.reject),
                               ('Edytuj [E]', lambda: self.edit('edit')),
                               ('Dodaj [A]', lambda: self.edit('add')), ('Cofnij [Z]', self.undo)]:
            ttk.Button(side, text=label, command=command).pack(fill='x', pady=2)

        footer = ttk.Frame(root, padding=6)
        footer.pack(fill='x')
        self.confidence = tk.DoubleVar(value=self.audit['confidence'] if self.audit else .25)
        if self.audit is None:
            tk.Scale(footer, label='Confidence', from_=MIN_CONFIDENCE, to=1, resolution=.01,
                     orient='horizontal', length=185, variable=self.confidence,
                     command=lambda _: self.finish_edit()).pack(side='left')
        for label, command in [('← Poprzednie', lambda: self.navigate(-1)),
                               ('Następne →', lambda: self.navigate(1)),
                               ('Zapisz zdjęcie [S]', self.save)]:
            ttk.Button(footer, text=label, command=command).pack(side='left', padx=4)
        self.status = ttk.Label(root, padding=6)
        self.status.pack(anchor='w')

        for key, command in [('Return', self.accept), ('d', self.reject), ('e', lambda: self.edit('edit')),
                             ('a', lambda: self.edit('add')), ('z', self.undo), ('s', self.save),
                             ('Left', lambda: self.navigate(-1)), ('Right', lambda: self.navigate(1))]:
            root.bind(f'<{key}>', lambda event, fn=command: fn())
        root.protocol('WM_DELETE_WINDOW', self.close)
        self.open_image(0)

    def open_image(self, index):
        path = self.paths[index]
        photo = read_photo(path, self.hashes[path])
        if path not in self.reviews:
            self.root.config(cursor='watch')
            self.root.update_idletasks()
            try:
                proposals = None
                if self.audit:
                    entry = self.audit_entries[path]
                    label = path.parent / 'labels' / path.with_suffix('.txt').name
                    if digest(label) != entry['label_sha256']:
                        raise ValueError(f'{path.name}: oznaczenia zmieniły się od skanowania. '
                                         'Przygotuj nową kolejkę, aby nie dodać powtórzonych ramek.')
                    proposals = entry['proposals']
                self.reviews[path] = PigReview(path, self.hashes[path], self.model, photo, proposals=proposals)
            finally:
                self.root.config(cursor='')
        self.stop_editing()
        self.index = index
        self.review = self.reviews[path]
        self.width, self.height = photo.size
        self.selected = None
        self.axes.clear()
        self.patches.clear()
        self.axes.imshow(photo, extent=(0, self.width, self.height, 0))
        self.axes.set_axis_off()
        self.render()

    def navigate(self, offset):
        index = self.index + offset
        if 0 <= index < len(self.paths):
            self.open_image(index)

    def render(self):
        if not hasattr(self, 'review'):
            return
        self.visible = self.review.visible(self.confidence.get())
        pending = [i for i in self.visible if not self.review.boxes[i].accepted]
        if self.hide_accepted.get():
            self.visible = pending
        if self.mode != 'add' and self.selected not in self.visible:
            if self.mode == 'edit':
                self.stop_editing()
            self.selected = next(iter(pending or self.visible), None)
        for patch in self.patches:
            patch.remove()
        self.patches.clear()
        self.listbox.delete(0, 'end')
        for row, i in enumerate(self.visible):
            box = self.review.boxes[i]
            active = i == self.selected
            label = 'zaakceptowana' if box.accepted else 'do weryfikacji'
            score = '' if box.score is None else f' · {box.score:.2f}'
            self.listbox.insert('end', f'{i + 1}. {label}{score}')
            if active:
                self.listbox.selection_set(row)
                self.listbox.see(row)
            x, y, w, h = box.xywh
            color = '#ffda44' if active else ('#38e192' if box.accepted else '#61bfff')
            patch = Rectangle(((x - w / 2) * self.width, (y - h / 2) * self.height),
                              w * self.width, h * self.height, fill=False, edgecolor=color,
                              linewidth=2.7 if active else 1.2,
                              alpha=.23 if self.mode != 'view' and not active else .95)
            self.axes.add_patch(patch)
            self.patches.append(patch)
        self.heading.config(text=f'{self.index + 1}/{len(self.paths)}   {self.review.image.name}'
                                 f'   ·   Do weryfikacji: {len(pending)}')
        if self.audit:
            entry = self.audit_entries[self.review.image]
            self.heading.config(text=self.heading.cget('text') + f"   ·   Model: {Path(entry['model']).parents[1].name}")
        if self.mode == 'edit':
            hint = 'Przeciągnij wnętrze ramki lub uchwyt na krawędzi. Enter zatwierdza ramkę.'
        elif self.mode == 'add':
            hint = 'Obrysuj pominiętą świnię myszą, a następnie zatwierdź ramkę.'
        elif self.review.report and self.review.boxes == self.review.checkpoint:
            hint = 'Zapisano etykiety i raport importu.'
        else:
            hint = 'Wybierz ramkę na zdjęciu lub na liście. Strzałki zmieniają zdjęcie.'
        self.status.config(text=hint)
        self.canvas.draw_idle()

    def list_select(self, event):
        rows = self.listbox.curselection()
        if rows and self.selected != self.visible[rows[0]]:
            self.stop_editing()
            self.selected = self.visible[rows[0]]
            self.render()

    def pick(self, event):
        if self.mode != 'view' or event.inaxes != self.axes or event.button != 1:
            return
        hits = [i for i, patch in zip(self.visible, self.patches) if patch.contains(event)[0]]
        if hits:
            pos = (hits.index(self.selected) + 1) % len(hits) if self.selected in hits else 0
            self.selected = hits[pos]
            self.render()

    def stop_editing(self):
        if self.selector is not None:
            self.selector.disconnect_events()
            for artist in self.selector.artists:
                artist.remove()
            self.selector = None
        self.mode = 'view'

    def edit(self, mode):
        if mode == 'edit' and self.selected is None:
            return
        self.stop_editing()
        self.mode = mode
        if mode == 'add':
            self.selected = None
        self.selector = RectangleSelector(self.axes, self.draw_box, interactive=True, button=[1],
                                          drag_from_anywhere=True, minspanx=1, minspany=1,
                                          state_modifier_keys={'rotate': 'none'},
                                          props={'facecolor': 'none', 'edgecolor': 'yellow', 'linewidth': 2})
        if mode == 'edit':
            x, y, w, h = self.review.boxes[self.selected].xywh
            self.selector.extents = ((x - w / 2) * self.width, (x + w / 2) * self.width,
                                     (y - h / 2) * self.height, (y + h / 2) * self.height)
            self.selector.set_visible(True)
        self.render()

    def draw_box(self, start, end):
        left, right = sorted((start.xdata / self.width, end.xdata / self.width))
        top, bottom = sorted((start.ydata / self.height, end.ydata / self.height))
        if left >= right or top >= bottom:
            return
        box = Box(((left + right) / 2, (top + bottom) / 2, right - left, bottom - top))
        index = self.selected if self.mode == 'edit' else None
        try:
            self.review.change(index, box)
        except ValueError as exc:
            messagebox.showwarning('Ramka świni', str(exc), parent=self.root)
            self.root.after_idle(self.finish_edit)
            return
        self.selected = len(self.review.boxes) - 1 if index is None else index
        self.mode = 'edit'
        self.render()

    def finish_edit(self):
        self.stop_editing()
        self.render()

    def accept(self):
        if self.selected is not None:
            self.review.accept(self.selected)
            self.selected = None
            self.finish_edit()

    def reject(self):
        if self.selected is not None:
            self.review.change(self.selected, None)
            self.selected = None
            self.finish_edit()

    def undo(self):
        self.review.undo()
        self.selected = None
        self.finish_edit()

    def save(self):
        confidence = self.confidence.get()
        content = self.review.reviewed_content(confidence)
        if not content and not messagebox.askyesno('Zdjęcie bez świń',
                'Czy na pewno na tym zdjęciu nie ma żadnej świni?', default='no', parent=self.root):
            return
        replacing = self.review.needs_replacement(content)
        if replacing and not messagebox.askyesno('Zmiana istniejących adnotacji',
                f'Zastąpić dotychczasowe ramki w {self.review.label.name} zweryfikowanym zestawem?',
                default='no', parent=self.root):
            return
        warning = self.review.save(confidence, replace_existing=replacing, confirm_empty=not content)
        if self.audit_path:
            mark_reviewed(self.audit_path, self.review.image, self.review.label)
        if warning:
            messagebox.showwarning('Zdjęcie zapisane · uwagi importera', warning, parent=self.root)
        self.finish_edit()
        self.navigate(1)

    def close(self):
        dirty = sum(review.boxes != review.checkpoint for review in self.reviews.values())
        if dirty and not messagebox.askyesno('Niezapisane zmiany',
                f'Liczba zdjęć z niezapisanymi decyzjami: {dirty}. Zamknąć i odrzucić te zmiany?',
                default='no', parent=self.root):
            return
        self.root.quit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', type=Path, help='Kolejka brakujących oznaczeń przygotowana w 06_02.')
    args = parser.parse_args()
    root = tk.Tk()
    root.withdraw()
    try:
        if args.audit:
            audit = json.loads(args.audit.read_text())
            images = {settings.ROOT / row['image']: row['image_sha256']
                      for row in audit['entries'] if row['status'] == 'pending'}
            if not images:
                messagebox.showinfo('Przegląd zakończony', 'Brak zdjęć oczekujących na przegląd.', parent=root)
                return
            root.report_callback_exception = lambda kind, error, tb: messagebox.showerror(
                'Błąd weryfikacji', str(error), parent=root)
            ReviewWindow(root, None, images, audit_path=args.audit)
            root.deiconify()
            root.mainloop()
            return
        ids = completed_recordings()
        if not ids:
            messagebox.showinfo('Wybór nagrania', 'Brak nagrań z ukończoną ekstrakcją klatek.', parent=root)
            return
        while ids:
            ident = RecordingDialog(root, ids).result
            if not ident:
                return
            images = unannotated_frames(ident)
            if images:
                break
            messagebox.showinfo('Nagranie opisane', f'{ident}: brak klatek do adnotacji.', parent=root)
            ids.remove(ident)
        else:
            return
        weights = filedialog.askopenfilename(parent=root, title='Wybierz własny model YOLO (best.pt)',
            initialdir=settings.ROOT / 'results' / 'training', filetypes=[('Wagi YOLO', '*.pt')])
        if not weights:
            return
        model = load_pig_model(Path(weights))
        root.report_callback_exception = lambda kind, error, tb: messagebox.showerror(
            'Błąd weryfikacji', str(error), parent=root)
        ReviewWindow(root, model, images)
        root.deiconify()
        root.mainloop()
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        messagebox.showerror('Błąd otwarcia edytora', str(exc), parent=root)
        raise
    finally:
        root.destroy()


if __name__ == '__main__':
    main()
