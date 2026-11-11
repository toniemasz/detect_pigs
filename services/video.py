"""Odczyt fragmentu nagrania i zapis oznaczonych klatek do MP4."""
from contextlib import contextmanager
from datetime import datetime
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

from configs import settings
from .annotations import class_mapping
from .datasets import TRAINING_DIR
from .io import absolute
from .recordings import read_registry


def list_inputs():
    """Wypisz dostępne ID nagrań i lokalne checkpointy."""
    print('Nagrania:')
    for ident, row in sorted(read_registry().items()):
        path = row.get('filepath')
        available = path and absolute(path).is_file()
        print(ident, path if available else 'brak pliku źródłowego')
    print('\nWagi:')
    for path in sorted(TRAINING_DIR.glob('*/weights/*.pt')):
        print(path.relative_to(settings.ROOT))


def load_pig_model(weights):
    from ultralytics import YOLO

    path = absolute(weights)
    if not path.is_file():
        raise FileNotFoundError(path)
    model = YOLO(str(path))
    if model.task != 'detect':
        raise ValueError('Wybierz model detekcji.')
    class_mapping({'names': model.names})
    return model


def video_frames(path, info, start=0, duration=None):
    """Czytaj wyłącznie klatki wybranego przedziału. Czasy w sekundach."""
    import cv2

    fps = info['frame_rate']
    end = info['duration'] if duration is None else start + duration
    if not 0 <= start < end <= info['duration'] + 1e-9:
        raise ValueError(f"Podaj przedział w zakresie 0–{info['duration']:.3f} s.")
    first = math.ceil(start * fps - 1e-9)
    stop = min(info['total_frame_count'], math.ceil(end * fps - 1e-9))
    if first >= stop:
        raise ValueError('W wybranym przedziale nie ma klatek.')
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise OSError(f'Nie można otworzyć {path}.')
        if first and (not cap.set(cv2.CAP_PROP_POS_FRAMES, first)
                      or round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != first):
            raise OSError(f'Nie można przejść do klatki {first}.')
        for index in range(first, stop):
            ok, frame = cap.read()
            if not ok:
                raise OSError(f'Błąd odczytu klatki {index} z {path}.')
            yield frame
    finally:
        cap.release()


def video_path(folder, recording_id):
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    return settings.ROOT / 'results' / folder / f'{recording_id}_{stamp}.mp4'


@contextmanager
def write_video(path, info):
    """Zapisuj oznaczone klatki i aktualizuj jeden podgląd w notebooku."""
    import cv2
    from IPython.display import DisplayHandle, Image

    w, h = info['frame_width'], info['frame_height']
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    preview = DisplayHandle()
    last_preview = None
    with TemporaryDirectory(dir=path.parent) as tmp:
        mp4 = Path(tmp) / 'video.mp4'
        args = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-n', '-f', 'rawvideo',
                '-pixel_format', 'bgr24', '-video_size', f'{w}x{h}', '-framerate', str(info['frame_rate']),
                '-i', 'pipe:0', '-an', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-c:v', 'libx264',
                '-preset', 'veryfast', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(mp4)]
        with subprocess.Popen(args, stdin=subprocess.PIPE) as encoder:
            def write(frame):
                nonlocal last_preview
                if frame.shape != (h, w, 3):
                    raise ValueError('Wymiary klatki nie odpowiadają nagłówkowi nagrania.')
                encoder.stdin.write(frame.tobytes())
                now = time.monotonic()
                if last_preview is None or now - last_preview >= 0.1:
                    scale = min(1.0, 800 / w)
                    small = cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))))
                    ok, jpeg = cv2.imencode('.jpg', small)
                    if not ok:
                        raise OSError('Nie można zakodować podglądu klatki.')
                    show = preview.display if last_preview is None else preview.update
                    show(Image(data=jpeg.tobytes(), format='jpeg'))
                    last_preview = now

            try:
                yield write
                encoder.stdin.close()
                if encoder.wait() != 0:
                    raise OSError('FFmpeg nie ukończył zapisu filmu.')
            finally:
                if encoder.poll() is None:
                    encoder.kill()
        os.link(mp4, path)  # opublikuj gotowy film bez nadpisywania wcześniejszych wyników


def render_video(path, video, info, start, duration, predict, **options):
    with write_video(path, info) as write:
        for frame in video_frames(video, info, start, duration):
            result = predict(frame, save=False, verbose=False, **options)[0]
            write(result.plot())
