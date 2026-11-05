"""Domyślne parametry zmieniane w oknie etapu 05."""
PARAMETERS = {'epochs': 100, 'imgsz': 640, 'batch': 8, 'patience': 20, 'seed': 42}
OFFICIAL_MODELS = tuple(f'yolo11{size}' for size in 'nslmx')
