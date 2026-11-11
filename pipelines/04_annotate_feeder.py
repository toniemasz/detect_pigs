"""Ręczna adnotacja paśnika na klatkach z zatwierdzonymi etykietami świń.

Uruchom w PyCharm lub: python -m pipelines.04_annotate_feeder rec_0002
Popraw zapisane klatki: python -m pipelines.04_annotate_feeder rec_0002 --edytuj-zapisane
Strzałki przeglądają klatki. Enter zatwierdza klatkę w sesji.
Zapis nagrania wymaga zatwierdzenia wszystkich klatek.
Plik feeder/labels/<klatka>.txt zawiera ramki świń i od zera do dwóch ramek Feeder.
"""
import argparse
import json
import math
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from configs import settings
from services.datasets import approved_labels, recording_samples
from services.frames import extraction_folder
from services.io import atomic_write, write_new
from services.recordings import read_registry


RECORDING_IDS = []  # Pusta lista wybiera wszystkie nagrania z etykietami świń.
EDIT_SAVED = False  # True pozwala poprawić również zapisane klatki.
WINDOW = 'Adnotacja pasnika'
HEADER = 130
SCOPE_BUTTONS = ((425, 568, 'Tylko ta klatka', 'current'),
                 (580, 796, 'Zastosuj do nastepnych', 'following'))
# Kody waitKeyEx dla Cocoa, GTK, Qt i Windows.
LEFT_KEYS = (0xf702, 0xff51, 0x01000012, 0x250000)
RIGHT_KEYS = (0xf703, 0xff53, 0x01000014, 0x270000)


def dialog(title, message, *, confirm=False):
    if sys.platform == 'darwin':
        buttons = ('buttons {"Wróć", "Zatwierdź"} default button "Wróć"'
                   if confirm else 'buttons {"OK"} default button "OK"')
        script = ('on run argv\nactivate\nreturn button returned of (display dialog '
                  f'(item 2 of argv) with title (item 1 of argv) with icon caution {buttons})\nend run')
        result = subprocess.run(['osascript', '-e', script, title, message],
                                capture_output=True, text=True)
        if result.returncode and '(-128)' not in result.stderr:
            raise RuntimeError(result.stderr.strip())
        return result.stdout.strip() == 'Zatwierdź'

    from tkinter import messagebox
    if confirm:
        return messagebox.askyesno(title, message, icon='warning', default='no')
    messagebox.showwarning(title, message)


@dataclass
class ReviewFrame:
    image: Path
    pigs: bytes
    saved: bytes | None
    original: list | None
    boxes: list | None
    proposed: list | None
    accepted: bool
    scope: str | None = None


class FrameEditor:
    def __init__(self, frame, position, has_following):
        self.frame = frame
        image = frame.image
        photo = cv2.imread(str(image))
        if photo is None:
            raise ValueError(f'Nie można odczytać zdjęcia: {image}')
        h, w = photo.shape[:2]
        scale = min(1, 1120 / w, 680 / h)
        self.width, self.height = round(w * scale), round(h * scale)
        preview = cv2.resize(photo, (self.width, self.height), interpolation=cv2.INTER_AREA)
        self.background = cv2.copyMakeBorder(preview, HEADER, 0, 0, max(0, 800 - self.width),
                                             cv2.BORDER_CONSTANT, value=(35, 35, 35))
        self.sizes = (self.width, self.height) * 2
        self.original = {}
        self.boxes = self.preview_boxes(frame.boxes or [])
        self.proposed = None if frame.proposed is None else self.preview_boxes(frame.proposed)
        stage = 'Pierwsza adnotacja - wzorzec' if frame.boxes is None else 'Weryfikacja ramek'
        self.title = f'{image.stem}   {position}   {stage}'
        self.has_following = has_following
        self.selected = None
        self.adding = not self.boxes
        self.scope = frame.scope
        self.start = self.fixed_corner = self.draft = None

    def preview_boxes(self, boxes):
        pixels = [tuple(round(v * size) for v, size in zip(rect, self.sizes)) for rect in boxes]
        self.original.update(zip(pixels, boxes))
        return pixels

    def needs_scope(self):
        return (self.has_following and self.proposed is not None
                and self.boxes != self.proposed and self.scope is None)

    def buttons(self):
        buttons = []
        if len(self.boxes) < 2:
            buttons.append((10, 185, 'Dodaj pasnik [A]', 'add'))
        if self.selected is not None:
            buttons.append((195, 410, 'Usun zaznaczony [D]', 'delete'))
        if self.needs_scope():
            buttons.extend(SCOPE_BUTTONS)
        return buttons

    def display(self):
        canvas = self.background.copy()
        shown = self.boxes.copy()
        if self.draft is not None:
            if self.adding:
                shown.append(self.draft)
            else:
                shown[self.selected] = self.draft
        for i, (left, top, right, bottom) in enumerate(shown):
            active = i == self.selected or i == len(self.boxes)
            color = (0, 220, 255) if active else (160, 255, 50)
            top, bottom = top + HEADER, bottom + HEADER
            cv2.rectangle(canvas, (left, top), (right - 1, bottom - 1), color, 2)
            cv2.putText(canvas, f'Feeder {i + 1}', (left, max(HEADER + 15, top - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1, cv2.LINE_AA)
            if active:
                for x in (left, right):
                    for y in (top, bottom):
                        cv2.circle(canvas, (x, y), 4, color, -1)
        if self.needs_scope():
            hint = 'Czy zastosowac ten zestaw ramek rowniez do nastepnych klatek?'
        elif self.adding:
            hint = 'Przeciagnij, aby dodac ramke | Enter: zatwierdz widoczny zestaw'
        else:
            hint = 'Kliknij ramke | Przeciagnij wnetrze lub naroznik | Enter: zatwierdz'
        if self.scope:
            hint = 'Tylko ta klatka' if self.scope == 'current' else 'Ta i nastepne klatki'
            hint += ' | Enter: zatwierdz zestaw'
        status = 'ZAAKCEPTOWANA' if self.frame.accepted else 'DO AKCEPTACJI'
        for y, text in [(22, f'{self.title}   |   {status}'), (49, hint),
                        (118, 'Strzalki: poprzednia / nastepna klatka | Esc: odrzuc sesje nagrania')]:
            cv2.putText(canvas, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, .55,
                        (245, 245, 245), 1, cv2.LINE_AA)
        for left, right, text, _ in self.buttons():
            cv2.rectangle(canvas, (left, 58), (right, 92), (85, 85, 85), -1)
            cv2.putText(canvas, text, (left + 10, 81), cv2.FONT_HERSHEY_SIMPLEX,
                        .55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(WINDOW, canvas)

    def action(self, action):
        if action == 'add' and len(self.boxes) < 2:
            self.adding = True
            self.selected = None
        elif action == 'delete' and self.selected is not None:
            del self.boxes[self.selected]
            self.frame.accepted = False
            self.selected = None
            self.adding = not self.boxes
            self.scope = None
        elif action in ('current', 'following'):
            self.scope = action
        self.display()

    def pick(self, x, y):
        # Narożnik ma pierwszeństwo nawet przy stykających się ramkach.
        order = sorted(range(len(self.boxes)), key=lambda i: i != self.selected)
        for i in order:
            left, top, right, bottom = self.boxes[i]
            for cx, opposite_x in ((left, right), (right, left)):
                for cy, opposite_y in ((top, bottom), (bottom, top)):
                    if abs(x - cx) <= 6 and abs(y - cy) <= 6:
                        return i, (opposite_x, opposite_y)
        for i in order:
            left, top, right, bottom = self.boxes[i]
            if left <= x < right and top <= y < bottom:
                return i, None
        return None, None

    def mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and 58 <= y <= 92:
            for left, right, _, action in self.buttons():
                if left <= x <= right:
                    self.action(action)
                    break
            return
        y -= HEADER
        if event == cv2.EVENT_LBUTTONDOWN:
            if not (0 <= x < self.width and 0 <= y < self.height):
                return
            if self.adding:
                self.fixed_corner = (x, y)
            else:
                self.selected, self.fixed_corner = self.pick(x, y)
                if self.selected is None:
                    self.display()
                    return
            self.start = (x, y)
            self.display()
            return
        if self.start is None or event not in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP):
            return
        x, y = max(0, min(self.width, x)), max(0, min(self.height, y))
        self.draft = None
        if (x, y) != self.start:
            if self.fixed_corner is not None:
                ax, ay = self.fixed_corner
                if x != ax and y != ay:
                    self.draft = min(ax, x), min(ay, y), max(ax, x), max(ay, y)
            else:
                left, top, right, bottom = self.boxes[self.selected]
                dx = max(-left, min(self.width - right, x - self.start[0]))
                dy = max(-top, min(self.height - bottom, y - self.start[1]))
                self.draft = left + dx, top + dy, right + dx, bottom + dy
        if event == cv2.EVENT_LBUTTONUP:
            if self.draft is not None:
                if self.adding or self.boxes[self.selected] != self.draft:
                    self.frame.accepted = False
                    self.scope = None
                if self.adding:
                    self.selected = len(self.boxes)
                    self.boxes.append(self.draft)
                    self.adding = False
                else:
                    self.boxes[self.selected] = self.draft
                if self.proposed is None:
                    self.proposed = self.boxes.copy()
            elif self.adding and (x, y) == self.start:
                self.selected, _ = self.pick(x, y)
                self.adding = self.selected is None
            self.start = self.draft = None
        self.display()

    def normalized(self, boxes):
        return [self.original[rect] if rect in self.original else
                [v / size for v, size in zip(rect, self.sizes)] for rect in boxes]

    def review(self):
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        self.display()
        cv2.setMouseCallback(WINDOW, self.mouse)
        while True:
            key = cv2.waitKeyEx(40)
            if key == 27 or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return None
            if self.start is not None:
                continue
            if key in LEFT_KEYS:
                return 'previous'
            if key in RIGHT_KEYS:
                return 'next'
            if key in (ord('a'), ord('A')):
                self.action('add')
            elif key in (8, 127, ord('d'), ord('D')):
                self.action('delete')
            elif key in (ord('1'), ord('2'), ord('e'), ord('E')) and self.boxes:
                index = key - ord('1') if key in (ord('1'), ord('2')) else self.selected or 0
                if index < len(self.boxes):
                    self.selected, self.adding = index, False
                    self.display()
            elif key in (10, 13):
                if not self.boxes and not dialog('Brak paśnika', 'Nie zaznaczyłeś paśnika. '
                                                 'Czy zatwierdzić klatkę bez paśnika?', confirm=True):
                    continue
                if self.needs_scope():
                    dialog('Zakres zmiany', 'Wybierz „Tylko ta klatka” lub „Zastosuj do następnych”.')
                    continue
                return 'accept'


def saved_feeders(saved, pigs, target):
    if not saved.startswith(pigs):
        raise ValueError(f'{target}: zapis nie odpowiada bieżącym etykietom świń.')
    boxes = []
    for line in saved[len(pigs):].splitlines():
        fields = line.split()
        if len(fields) != 5 or fields[0] != b'1':
            raise ValueError(f'{target}: nieprawidłowa etykieta Feeder.')
        cx, cy, w, h = map(float, fields[1:])
        rect = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
        if w <= 0 or h <= 0 or not all(math.isfinite(v) and -1e-8 <= v <= 1 + 1e-8 for v in rect):
            raise ValueError(f'{target}: nieprawidłowe współrzędne paśnika.')
        boxes.append([min(1, max(0, v)) for v in rect])
    if len(boxes) > 2:
        raise ValueError(f'{target}: więcej niż dwa paśniki.')
    return boxes


def save_recording(folder, labels, reference):
    # Nowe nagranie publikujemy przez zmianę nazwy gotowego katalogu.
    with TemporaryDirectory(dir=folder.parent) as temporary:
        destination = folder if folder.exists() else Path(temporary) / 'feeder'
        (destination / 'labels').mkdir(parents=True, exist_ok=True)
        for name, (previous, _) in labels.items():
            target = destination / 'labels' / name
            existing = target.read_bytes() if target.exists() else None
            if existing != previous:
                raise ValueError(f'{target}: plik zmienił się podczas weryfikacji.')
        write_new(destination / 'classes.txt', f'{settings.CLASS_NAME}\nFeeder\n'.encode())
        for name, (previous, content) in labels.items():
            target = destination / 'labels' / name
            if previous is None:
                write_new(target, content)
            else:
                atomic_write(target, content.decode('utf-8'))
        atomic_write(destination / 'reference.json', json.dumps(reference) + '\n')
        if destination != folder:
            destination.rename(folder)


def annotate_recording(ident, approvals, edit_saved=False):
    samples = recording_samples(ident, approvals)
    folder = extraction_folder(ident) / 'feeder'
    template = folder / 'reference.json'
    reference = json.loads(template.read_text(encoding='utf-8')) if template.exists() else None
    if reference and isinstance(reference[0], (int, float)):
        reference = [reference]  # Wcześniejszy format z jednym paśnikiem.
    saved_reference = reference
    if not samples:
        print(f'{ident}: brak zatwierdzonych klatek.')
        return True
    frames = []
    for image, pig_label, _, _ in samples:
        target = folder / 'labels' / pig_label.name
        pigs = pig_label.read_bytes()
        if pigs and not pigs.endswith(b'\n'):
            pigs += b'\n'
        saved = target.read_bytes() if target.exists() else None
        original = saved_feeders(saved, pigs, target) if saved is not None else None
        boxes = original if original is not None else reference
        frames.append(ReviewFrame(image, pigs, saved, original, boxes, boxes, saved is not None))

    index = 0 if edit_saved else next((i for i, f in enumerate(frames) if not f.accepted), len(frames))
    while index < len(frames):
        frame = frames[index]
        editor = FrameEditor(frame, f'{index + 1}/{len(frames)}', index + 1 < len(frames))
        action = editor.review()
        if action is None:
            print(f'{ident}: odrzucono bieżącą sesję.')
            return False

        if editor.proposed is not None or action == 'accept':
            frame.boxes = editor.normalized(editor.boxes)
            frame.proposed = editor.normalized(editor.proposed or [])
        frame.scope = editor.scope
        if action == 'previous':
            index = max(0, index - 1)
            continue
        if action == 'next':
            index = min(len(frames) - 1, index + 1)
            continue

        if frame.scope == 'following' or reference is None:
            first_template = reference is None and frame.scope != 'following'
            reference = frame.proposed if first_template else frame.boxes
            for later in frames[index + 1:]:
                if first_template and later.boxes is not None:
                    continue
                if later.boxes != reference:
                    later.boxes = later.proposed = reference
                    later.accepted = False
                    later.scope = None
        frame.accepted = True
        frame.proposed = frame.boxes
        frame.scope = None
        if index + 1 < len(frames):
            index += 1
        else:
            index = next((i for i, f in enumerate(frames) if not f.accepted), len(frames))
            if index < len(frames):
                dialog('Nagranie wymaga weryfikacji', f'Klatka {index + 1} wymaga akceptacji. '
                       'Wrócisz do niej przed zapisem nagrania.')

    labels = {}
    for frame in frames:
        if frame.saved is not None and frame.original == frame.boxes:
            continue
        lines = []
        for left, top, right, bottom in frame.boxes:
            cx, cy = (left + right) / 2, (top + bottom) / 2
            lines.append(f'1 {cx:.9f} {cy:.9f} {right - left:.9f} {bottom - top:.9f}\n')
        content = frame.pigs + ''.join(lines).encode()
        if content != frame.saved:
            labels[frame.image.with_suffix('.txt').name] = frame.saved, content
    if labels or reference != saved_reference:
        save_recording(folder, labels, reference)
    print(f'{ident}: zatwierdzone klatki {len(samples)}/{len(samples)}. {folder / "labels"}')
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nagrania', nargs='*', help='np. rec_0002 rec_0003')
    parser.add_argument('--edytuj-zapisane', action='store_true', default=EDIT_SAVED,
                        help='Otwórz również klatki z zapisanymi adnotacjami paśników.')
    args = parser.parse_args()
    ids = args.nagrania or RECORDING_IDS
    if not ids:
        ids = [ident for ident in sorted(read_registry())
               if any((extraction_folder(ident) / 'labels').glob('*.txt'))]
    if not ids:
        print('Brak nagrań z etykietami świń.')
    else:
        approvals = approved_labels()
        for ident in ids:
            if not annotate_recording(ident, approvals, args.edytuj_zapisane):
                break


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError, cv2.error) as exc:
        dialog('Błąd adnotacji paśnika', str(exc))
        raise
    finally:
        cv2.destroyAllWindows()
