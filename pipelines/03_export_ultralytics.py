"""Eksport wskazanych nagrań do paczki Ultralytics."""
RECORDING_IDS = ['rec_0001']
EXPORT_NAME = None

if __name__ == '__main__':
    from services import exports
    print(exports.export_recordings(RECORDING_IDS, name=EXPORT_NAME))
# Jawny wybór ID: exports.completed_recordings() albo exports.pending_recordings().
