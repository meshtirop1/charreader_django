from django.apps import AppConfig


class PredictorConfig(AppConfig):
    name = 'predictor'
    verbose_name = 'Predictor'

    # Active model (one at a time)
    model      = None
    label_map  = None
    model_name = None
    backend    = None       # 'keras' | 'torch'

    # Pending challenge sessions  {session_id: {'path': str, 'ext': str, 'filename': str}}
    pending = {}

    def ready(self):
        label_map = {i: str(i) for i in range(10)}
        label_map.update({i + 10: chr(65 + i) for i in range(26)})
        label_map.update({i + 36: chr(97 + i) for i in range(26)})
        PredictorConfig.label_map = label_map
