"""Sprawdzamy logikę selektora i funkcji extract_frames bez otwierania okien ani bazy."""
import pytest

from pipelines.dane import roi as video


class Recording(dict):
    filepath = "test.mp4"


@pytest.mark.parametrize("selection, expected", [((100, 50, 300, 200), [300, 150, 900, 600]),
                                                (None, None),
                                                ((0, 0, 960, 540), [0, 0, 2880, 1620]),
                                                ({"polygon": [[10, 20], [30, 20], [10, 40]]},
                                                 {"polygon": [[30, 60], [90, 60], [30, 120]]})])
def test_roi_preview_mapping_and_cancel(monkeypatch, selection, expected):
    import cv2
    import numpy as np
    image = np.zeros((1620, 2880, 3), dtype=np.uint8)
    released = []
    class Capture:
        def read(self): return True, image
        def release(self): released.append(True)
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: Capture())
    def select(preview, recording_id):
        assert recording_id == "REC_0001"
        assert preview.shape[:2] == (540, 960)
        return selection
    monkeypatch.setattr(video, "_select_preview_roi", select)
    recording = Recording(recording_id="REC_0001", filepath="test.mp4")
    if expected is None:
        with pytest.raises(ValueError):
            video.select_video_roi(recording["filepath"], recording["recording_id"])
    else:
        assert video.select_video_roi(recording["filepath"], recording["recording_id"]) == expected
    assert released



@pytest.mark.parametrize("mode", ["drag", "full_key", "full_button", "cancel", "reset", "empty_enter", "polygon", "polygon_undo"])
def test_selector_mouse_buttons_keys_and_redraws(monkeypatch, mode):
    import cv2
    import numpy as np
    callback, rendered, closed = [], [], []
    monkeypatch.setattr(cv2, "namedWindow", lambda *args: None)
    monkeypatch.setattr(cv2, "setMouseCallback", lambda name, fn: callback.append(fn))
    monkeypatch.setattr(cv2, "imshow", lambda name, image: rendered.append(image.copy()))
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: 1)
    monkeypatch.setattr(cv2, "destroyWindow", lambda name: closed.append(name))
    def drag():
        # Od prawego dolnego rogu do lewego górnego; pozycja Y zawiera pasek narzędzi.
        callback[0](cv2.EVENT_LBUTTONDOWN, 400, 406, 0, None)
        callback[0](cv2.EVENT_MOUSEMOVE, 100, 156, 0, None)
        callback[0](cv2.EVENT_LBUTTONUP, 100, 156, 0, None)
        return -1
    def button():
        callback[0](cv2.EVENT_LBUTTONDOWN, 250, 75, 0, None)
        return -1
    def polygon():
        for x, y in [(100, 156), (400, 156), (100, 406)]:
            callback[0](cv2.EVENT_LBUTTONDOWN, x, y, 0, None)
        return -1
    def undo():
        callback[0](cv2.EVENT_LBUTTONDOWN, 400, 406, 0, None)
        callback[0](cv2.EVENT_RBUTTONDOWN, 400, 406, 0, None)
        return -1
    schedules = {
        "drag": [lambda: -1, drag, lambda: 13],
        "full_key": [lambda: ord("f")],
        "full_button": [button],
        "cancel": [lambda: 27],
        "reset": [drag, lambda: ord("r"), lambda: ord("f")],
        "empty_enter": [lambda: 13, lambda: ord("f")],
        "polygon": [lambda: ord("p"), polygon, lambda: 13],
        "polygon_undo": [lambda: ord("p"), polygon, undo, lambda: 13],
    }
    steps = iter(schedules[mode])
    monkeypatch.setattr(cv2, "waitKey", lambda delay: next(steps, lambda: -1)())
    selected = video._select_preview_roi(np.full((540, 960, 3), 200, dtype=np.uint8), "REC_0001")
    if mode == "cancel":
        assert selected is None
    elif mode.startswith("polygon"):
        assert selected == {"polygon": [[100, 50], [400, 50], [100, 300]]}
        assert rendered[-1][500, 800, 0] < rendered[-1][206, 150, 0]
    elif mode == "drag":
        assert selected == (100, 50, 300, 250)
        assert len(rendered) == 2  # brak ponownego rysowania przy bezczynności
        assert rendered[-1][500, 800, 0] < rendered[-1][206, 200, 0]
    else:
        assert selected == (0, 0, 960, 540)
    assert closed


@pytest.mark.parametrize("points", [
    [[1, 1], [2, 2]],
    [[1, 1], [2, 2], [3, 3]],
    [[1, 1], [8, 8], [1, 8], [8, 1]],
    [[1, 1], [8, 1], [1, 1]],
    [[-1, 0], [8, 1], [1, 8]],
])
def test_polygon_rejects_invalid_shapes(points):
    with pytest.raises(ValueError):
        video._polygon_bounds(points, 10, 10)


def test_polygon_allows_concave_shape():
    assert video._polygon_bounds([[1, 1], [8, 1], [4, 4], [8, 8], [1, 8]], 10, 10) == [1, 1, 8, 8]
