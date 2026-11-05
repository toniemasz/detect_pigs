"""Natywny selektor prostokąta i wielokąta; podgląd do 960 × 540."""


def select_video_roi(source, recording_id):
    """Natywny selektor OpenCV na pierwszej klatce; wynik w pikselach źródła."""
    import cv2

    cap = cv2.VideoCapture(str(source))
    try:
        ok, image = cap.read()
        if not ok:
            raise ValueError(f"Nie można odczytać kadru: {source}")
    finally:
        cap.release()
    height, width = image.shape[:2]
    # Dekodujemy tylko jedną klatkę; interakcja pracuje na małym podglądzie.
    scale = min(1.0, 960 / width, 540 / height)
    preview = cv2.resize(image, (round(width * scale), round(height * scale)),
                         interpolation=cv2.INTER_AREA) if scale < 1 else image
    selection = _select_preview_roi(preview, recording_id)
    if selection is None:
        raise ValueError(f"anulowano ROI dla {recording_id}")
    # Osobne skale uwzględniają zaokrąglenie wymiarów podglądu.
    sx, sy = width / preview.shape[1], height / preview.shape[0]
    if isinstance(selection, dict):
        return {"polygon": [[min(width - 1, round(x * sx)), min(height - 1, round(y * sy))]
                            for x, y in selection["polygon"]]}
    x, y, w, h = selection
    left, top = round(x * sx), round(y * sy)
    right, bottom = min(width, round((x + w) * sx)), min(height, round((y + h) * sy))
    return [left, top, right - left, bottom - top]



def _select_preview_roi(preview, recording_id):
    """Lekki selektor: callback zmienia stan, rysowanie tylko po zmianie, do 30 FPS."""
    import cv2
    import numpy as np

    height, width = preview.shape[:2]
    header = 106
    title = f"Wybierz obszar - {recording_id}"
    state = {"start": None, "end": None, "dragging": False, "dirty": True, "action": None,
             "mode": "rectangle", "points": []}
    buttons = [(8, 174, "Zatwierdz [Enter]", "accept"),
               (184, 374, "Caly kadr [F]", "full"),
               (384, 550, "Od nowa [R]", "reset"),
               (560, 762, "Wielokat / Prost. [P]", "mode")]
    canvas_width = max(width, 774)
    background = np.full((height + header, canvas_width, 3), 32, dtype=np.uint8)
    background[header:, :width] = preview
    cv2.putText(background, f"{recording_id}: prostokat - przeciagnij | wielokat [P] - klikaj narozniki",
                (10, 23), cv2.FONT_HERSHEY_SIMPLEX, .5, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(background, "Enter: zapisz | PPM/Backspace: cofnij punkt | F: caly kadr | R: od nowa | Esc: anuluj",
                (10, 47), cv2.FONT_HERSHEY_SIMPLEX, .48, (200, 200, 200), 1, cv2.LINE_AA)
    for left, right, text, _ in buttons:
        cv2.rectangle(background, (left, 61), (right, 96), (75, 75, 75), -1)
        cv2.putText(background, text, (left + 7, 83), cv2.FONT_HERSHEY_SIMPLEX,
                    .46, (255, 255, 255), 1, cv2.LINE_AA)
    dimmed = (preview * .45).astype(np.uint8)

    def point(x, y):
        return max(0, min(width, x)), max(0, min(height, y - header))

    def mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if 61 <= y <= 96:
                for left, right, _, action in buttons:
                    if left <= x <= right:
                        state["action"] = action
                        return
            if header <= y < header + height and 0 <= x < width and state["mode"] == "polygon":
                vertex = point(x, y)
                if not state["points"] or state["points"][-1] != vertex:
                    state["points"].append(vertex)
                    state["dirty"] = True
            elif header <= y < header + height and 0 <= x < width:
                state.update(start=point(x, y), end=point(x, y), dragging=True, dirty=True)
        elif event == cv2.EVENT_RBUTTONDOWN and state["mode"] == "polygon":
            if state["points"]:
                state["points"].pop()
                state["dirty"] = True
        elif state["dragging"] and event in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP):
            new = point(x, y)
            if new != state["end"] or event == cv2.EVENT_LBUTTONUP:
                state.update(end=new, dirty=True)
            if event == cv2.EVENT_LBUTTONUP:
                state["dragging"] = False

    def rectangle():
        if state["start"] is None or state["end"] is None:
            return None
        x0, y0 = state["start"]
        x1, y1 = state["end"]
        x, y = min(x0, x1), min(y0, y1)
        w, h = abs(x1 - x0), abs(y1 - y0)
        return (x, y, w, h) if w > 0 and h > 0 else None

    print(f"{recording_id}: zaznacz myszą lub kliknij 'Cały kadr' (F). Enter zatwierdza; Esc anuluje.")
    try:
        cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(title, mouse)
        while True:
            if state["dirty"]:
                canvas = background.copy()
                if state["mode"] == "polygon":
                    cv2.rectangle(canvas, (560, 61), (762, 96), (40, 130, 60), -1)
                    cv2.putText(canvas, "Wielokat aktywny [P]", (567, 83), cv2.FONT_HERSHEY_SIMPLEX,
                                .46, (255, 255, 255), 1, cv2.LINE_AA)
                box = rectangle()
                if state["mode"] == "polygon" and state["points"]:
                    vertices = np.array(state["points"], dtype=np.int32)
                    if len(vertices) >= 3:
                        mask = np.zeros((height, width), dtype=np.uint8)
                        cv2.fillPoly(mask, [vertices], 255)
                        canvas[header:, :width] = np.where(mask[:, :, None] != 0, preview, dimmed)
                    shifted = vertices + np.array([0, header], dtype=np.int32)
                    cv2.polylines(canvas, [shifted], len(vertices) >= 3, (0, 230, 100), 2, cv2.LINE_AA)
                    for i, (px, py) in enumerate(shifted):
                        cv2.circle(canvas, (int(px), int(py)), 4, (0, 230, 100), -1)
                        cv2.putText(canvas, str(i+1), (int(px)+6, int(py)-6),
                                    cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 255, 100), 1, cv2.LINE_AA)
                elif box is not None:
                    x, y, w, h = box
                    canvas[header:, :width] = dimmed
                    canvas[header+y:header+y+h, x:x+w] = preview[y:y+h, x:x+w]
                    cv2.rectangle(canvas, (x, y + header), (x+w-1, y+h+header-1), (0, 230, 100), 2, cv2.LINE_AA)
                cv2.imshow(title, canvas)
                state["dirty"] = False
            key = cv2.waitKey(33) & 0xFF
            if key in (27, ord("c"), ord("C")):
                return None
            action = state["action"]
            state["action"] = None
            if key in (ord("f"), ord("F")) or action == "full":
                return (0, 0, width, height)
            if key in (ord("p"), ord("P")) or action == "mode":
                mode = "polygon" if state["mode"] == "rectangle" else "rectangle"
                state.update(mode=mode, points=[], start=None, end=None, dragging=False, dirty=True)
                print("Wielokąt: klikaj narożniki po obwodzie; Enter zatwierdza, PPM cofa punkt."
                      if mode == "polygon" else "Prostokąt: przeciągnij myszą i zatwierdź Enterem.")
            if key in (8, 127) and state["mode"] == "polygon" and state["points"]:
                state["points"].pop()
                state["dirty"] = True
            if key in (ord("r"), ord("R")) or action == "reset":
                state.update(start=None, end=None, points=[], dragging=False, dirty=True)
            if key in (10, 13, 32) or action == "accept":
                if state["mode"] == "polygon":
                    try:
                        _polygon_bounds(state["points"], width, height)
                    except ValueError as exc:
                        print(f"Popraw wielokąt: {exc}")
                    else:
                        return {"polygon": [list(p) for p in state["points"]]}
                elif not state["dragging"] and rectangle() is not None:
                    return rectangle()
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                return None
    except cv2.error as exc:
        raise RuntimeError("Wybór ROI wymaga OpenCV z GUI. Zainstaluj opencv-python "
                           "(nie headless) zgodnie z README i uruchom lokalnie w PyCharm/terminalu.") from exc
    finally:
        try:
            cv2.destroyWindow(title)
            cv2.waitKey(1)
        except cv2.error as exc:
            import warnings
            warnings.warn(f"Nie można zamknąć okna ROI: {exc}", RuntimeWarning)


def _polygon_bounds(points, width, height):
    """Prosty wielokąt bez przecięć; prostokąt obejmujący wszystkie jego piksele."""
    import cv2
    import numpy as np

    if len(points) < 3 or any(len(p) != 2 for p in points):
        raise ValueError("Zaznacz co najmniej 3 różne narożniki")
    if any(type(v) is not int for p in points for v in p):
        raise ValueError("Wierzchołki muszą być całkowitymi współrzędnymi pikseli")
    if len({tuple(p) for p in points}) != len(points):
        raise ValueError("Narożniki nie mogą się powtarzać")
    if any(not (0 <= x < width and 0 <= y < height) for x, y in points):
        raise ValueError("Wielokąt poza obrazem")

    def orientation(a, b, c):
        return (b[0]-a[0]) * (c[1]-a[1]) - (b[1]-a[1]) * (c[0]-a[0])

    def on_segment(a, b, c):
        return min(a[0], b[0]) <= c[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= c[1] <= max(a[1], b[1])

    n = len(points)
    for i in range(n):
        a, b = points[i], points[(i+1) % n]
        for j in range(i+1, n):
            if j == i+1 or (i == 0 and j == n-1):
                continue
            c, d = points[j], points[(j+1) % n]
            o1, o2 = orientation(a, b, c), orientation(a, b, d)
            o3, o4 = orientation(c, d, a), orientation(c, d, b)
            if (o1 * o2 < 0 and o3 * o4 < 0) or any((
                o1 == 0 and on_segment(a, b, c), o2 == 0 and on_segment(a, b, d),
                o3 == 0 and on_segment(c, d, a), o4 == 0 and on_segment(c, d, b))):
                raise ValueError("Krawędzie nie mogą się przecinać; klikaj narożniki po obwodzie")
    vertices = np.array(points, dtype=np.int32)
    if cv2.contourArea(vertices) < 1:
        raise ValueError("Wielokąt musi mieć niezerową powierzchnię")
    return list(cv2.boundingRect(vertices))

