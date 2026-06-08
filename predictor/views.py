import json
import base64
import io
import os
import uuid
import tempfile

import numpy as np
from PIL import Image

from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_POST

from .apps import PredictorConfig


# ── Shared field definitions ───────────────────────────────────────────────────

NUM_CLASSES_FIELD = {
    'id':      'num_classes',
    'label':   'Number of output classes',
    'type':    'select',
    'options': [
        {'value': 10, 'label': '10',  'description': 'Digits only  (0 – 9)'},
        {'value': 36, 'label': '36',  'description': 'Digits + Uppercase  (0–9, A–Z)'},
        {'value': 47, 'label': '47',  'description': 'EMNIST Balanced  (digits, A–Z, mixed lower)'},
        {'value': 62, 'label': '62',  'description': 'Full EMNIST  (0–9, A–Z, a–z)'},
    ],
}

ARCH_FIELD_H5 = {
    'id':      'architecture',
    'label':   'Model architecture  (.h5)',
    'type':    'select',
    'options': [
        {'value': 'simple_cnn', 'label': 'Simple CNN',
         'description': 'Conv2D(5×5, same) → MaxPool → Flatten → Dense(512) → Dense(N)'},
        {'value': 'charcnn_keras', 'label': 'CharCNN (Keras)',
         'description': '3 conv blocks (32→64→128) + AdaptivePool + Dense(512) → Dense(N)'},
    ],
}

ARCH_FIELD_PTH = {
    'id':      'architecture',
    'label':   'Model architecture  (.pth)',
    'type':    'select',
    'options': [
        {'value': 'charcnn', 'label': 'CharCNN',
         'description': '3 conv blocks (32→64→128) + AdaptivePool + Dense(512) → Dense(N)'},
    ],
}


def index(request):
    return render(request, 'predictor/index.html')


# ── /load-model/ ──────────────────────────────────────────────────────────────

ALLOWED_EXTENSIONS = ('.h5', '.pth')

@csrf_exempt
@require_POST
def load_model(request):
    """
    Upload a model file.
    - If everything can be auto-detected  → load immediately, return {ok: true}.
    - If anything is ambiguous            → store temp file, return {challenge: true, fields, session_id}.
    """
    f = request.FILES.get('model')
    if not f:
        return JsonResponse({'error': 'No file uploaded'}, status=400)

    ext = os.path.splitext(f.name)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        return JsonResponse(
            {'error': f'Unsupported type "{ext}". Upload a .h5 or .pth file.'},
            status=400,
        )

    # Discard any existing pending session (one-at-a-time)
    _clear_pending()

    # Save uploaded file to disk
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
    try:
        for chunk in f.chunks():
            tmp.write(chunk)
        tmp.close()
    except Exception as e:
        os.unlink(tmp.name)
        return JsonResponse({'error': str(e)}, status=400)

    # ── Try auto-load ──────────────────────────────────────────────────────────
    if ext == '.h5':
        result = _h5_probe(tmp.name)
    else:
        result = _pth_probe(tmp.name)

    if result['status'] == 'ok':
        # No challenge needed — load right away and clean up temp file
        try:
            model, backend, num_classes, input_shape = result['loader']()
            _apply_model(model, backend, f.name)
            os.unlink(tmp.name)
            return JsonResponse({
                'ok':          True,
                'name':        f.name,
                'backend':     backend,
                'input_shape': input_shape,
                'num_classes': num_classes,
            })
        except Exception as e:
            os.unlink(tmp.name)
            return JsonResponse({'error': str(e)}, status=400)

    # ── Challenge needed ───────────────────────────────────────────────────────
    sid = str(uuid.uuid4())
    PredictorConfig.pending[sid] = {
        'path':     tmp.name,
        'ext':      ext,
        'filename': f.name,
    }

    return JsonResponse({
        'challenge':  True,
        'session_id': sid,
        'filename':   f.name,
        'detected':   result.get('detected', {}),
        'fields':     result['fields'],
    })


# ── /configure-model/ ─────────────────────────────────────────────────────────

@csrf_exempt
@require_POST
def configure_model(request):
    """
    Receive user answers to a challenge and finish loading the model.
    Body: {session_id: str, answers: {field_id: value, ...}}
    """
    try:
        body    = json.loads(request.body)
        sid     = body.get('session_id')
        answers = body.get('answers', {})
    except Exception:
        return JsonResponse({'error': 'Invalid request body'}, status=400)

    session = PredictorConfig.pending.pop(sid, None)
    if not session:
        return JsonResponse(
            {'error': 'Session not found or expired. Please re-upload the file.'},
            status=400,
        )

    path, ext, filename = session['path'], session['ext'], session['filename']

    try:
        if ext == '.h5':
            model, backend, num_classes, input_shape = _load_h5_configured(path, answers)
        else:
            model, backend, num_classes, input_shape = _load_pth_configured(path, answers)

        _apply_model(model, backend, filename)
        return JsonResponse({
            'ok':          True,
            'name':        filename,
            'backend':     backend,
            'input_shape': input_shape,
            'num_classes': num_classes,
        })
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=400)
    finally:
        if os.path.exists(path):
            os.unlink(path)


# ── Probe helpers (decide: auto-load or challenge?) ────────────────────────────

def _h5_probe(path):
    """
    Try to load .h5 as a full saved model.
    Success  → {status:'ok', loader: callable}
    Failure  → {status:'challenge', fields, detected}
    """
    import tensorflow as tf
    try:
        model = tf.keras.models.load_model(path)
        # Full model — no questions needed
        num_classes = model.output_shape[-1]
        input_shape = str(model.input_shape)
        return {
            'status': 'ok',
            'loader': lambda: (model, 'keras', num_classes, input_shape),
        }
    except Exception:
        pass

    # Weights-only — we need num_classes and architecture from the user
    detected_classes = _h5_detect_classes(path)
    nc_field = dict(NUM_CLASSES_FIELD)
    nc_field['detected'] = detected_classes

    return {
        'status':   'challenge',
        'detected': {'num_classes': detected_classes},
        'fields':   [nc_field, ARCH_FIELD_H5],
    }


def _pth_probe(path):
    """
    Try to load .pth checkpoint.
    Checkpoint with num_classes  → auto-load.
    Raw state dict               → challenge for num_classes.
    """
    import torch
    try:
        ckpt = torch.load(path, map_location='cpu')
    except Exception as e:
        return {'status': 'challenge', 'fields': [dict(NUM_CLASSES_FIELD), ARCH_FIELD_PTH], 'detected': {}}

    if isinstance(ckpt, dict) and 'model_state_dict' in ckpt and 'num_classes' in ckpt:
        nc = ckpt['num_classes']
        sd = ckpt['model_state_dict']
        return {
            'status': 'ok',
            'loader': lambda: _build_and_load_pth(sd, nc),
        }

    # Raw state dict or incomplete checkpoint — need num_classes
    if isinstance(ckpt, dict):
        sd = ckpt.get('model_state_dict', ckpt)
    else:
        sd = {}

    detected = _pth_detect_classes(sd)
    nc_field = dict(NUM_CLASSES_FIELD)
    nc_field['detected'] = detected

    return {
        'status':   'challenge',
        'detected': {'num_classes': detected},
        'fields':   [nc_field, ARCH_FIELD_PTH],
    }


# ── Configured loaders ─────────────────────────────────────────────────────────

def _load_h5_configured(path, answers):
    import tensorflow as tf
    num_classes  = int(answers.get('num_classes', 62))
    architecture = answers.get('architecture', 'simple_cnn')

    model = _h5_build_model(num_classes, architecture)
    model.load_weights(path)
    return model, 'keras', num_classes, str(model.input_shape)


def _load_pth_configured(path, answers):
    import torch
    num_classes = int(answers.get('num_classes', 47))

    try:
        ckpt = torch.load(path, map_location='cpu')
    except Exception as e:
        raise ValueError(f'Cannot read .pth file: {e}')

    sd = ckpt.get('model_state_dict', ckpt) if isinstance(ckpt, dict) else ckpt
    return _build_and_load_pth(sd, num_classes)


# ── Build helpers ──────────────────────────────────────────────────────────────

def _h5_build_model(num_classes, architecture='simple_cnn'):
    import tensorflow as tf
    if architecture == 'charcnn_keras':
        return tf.keras.Sequential([
            tf.keras.layers.Input(shape=(28, 28, 1)),
            tf.keras.layers.Conv2D(32, 3, padding='same', activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Conv2D(32, 3, padding='same', activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D(), tf.keras.layers.Dropout(0.25),
            tf.keras.layers.Conv2D(64, 3, padding='same', activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Conv2D(64, 3, padding='same', activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D(), tf.keras.layers.Dropout(0.25),
            tf.keras.layers.Conv2D(128, 3, padding='same', activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(512, activation='relu'),
            tf.keras.layers.Dropout(0.5),
            tf.keras.layers.Dense(num_classes, activation='softmax'),
        ])
    # default: simple_cnn
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28, 1)),
        tf.keras.layers.Conv2D(32, (5, 5), padding='same', activation='relu'),
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
        tf.keras.layers.Dropout(0.25),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(512, activation='relu'),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(num_classes, activation='softmax'),
    ])


def _build_and_load_pth(state_dict, num_classes):
    model = _CharCNN(num_classes=num_classes)
    model.load_state_dict(state_dict)
    model.eval()
    return model, 'torch', num_classes, '(None, 1, 28, 28)'


# ── Utility ────────────────────────────────────────────────────────────────────

def _h5_detect_classes(path):
    import h5py
    best = 62
    with h5py.File(path, 'r') as f:
        for key in f.keys():
            grp = f[key]
            for sub in grp.keys():
                for w in grp[sub].keys():
                    data = grp[sub][w][:]
                    if len(data.shape) == 1 and data.shape[0] in (10, 36, 47, 62):
                        best = data.shape[0]
    return best


def _pth_detect_classes(state_dict):
    last_bias = None
    for k, v in state_dict.items():
        if 'bias' in k:
            try:
                import torch
                t = v if hasattr(v, 'dim') else torch.tensor(v)
                if t.dim() == 1:
                    last_bias = t
            except Exception:
                pass
    return int(last_bias.shape[0]) if last_bias is not None else 47


def _apply_model(model, backend, name):
    """Swap in the new model, discarding the previous one (one at a time)."""
    PredictorConfig.model      = model
    PredictorConfig.backend    = backend
    PredictorConfig.model_name = name


def _clear_pending():
    """Delete any temp files from unfinished sessions."""
    for sid, s in list(PredictorConfig.pending.items()):
        try:
            if os.path.exists(s['path']):
                os.unlink(s['path'])
        except Exception:
            pass
    PredictorConfig.pending.clear()


# ── PyTorch model wrapper ──────────────────────────────────────────────────────

class _CharCNN:
    """Wraps the PyTorch CharCNN net with a .predict() interface matching Keras."""

    def __init__(self, num_classes=47):
        import torch.nn as nn

        class _Net(nn.Module):
            def __init__(self, nc):
                super().__init__()
                self.block1 = nn.Sequential(
                    nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
                    nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
                    nn.MaxPool2d(2), nn.Dropout(0.25),
                )
                self.block2 = nn.Sequential(
                    nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
                    nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
                    nn.MaxPool2d(2), nn.Dropout(0.25),
                )
                self.block3 = nn.Sequential(
                    nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
                    nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
                    nn.AdaptiveAvgPool2d(3),
                )
                self.classifier = nn.Sequential(
                    nn.Flatten(),
                    nn.Linear(128 * 3 * 3, 512), nn.ReLU(inplace=True),
                    nn.Dropout(0.5),
                    nn.Linear(512, nc),
                )
            def forward(self, x):
                return self.classifier(self.block3(self.block2(self.block1(x))))

        self._net         = _Net(num_classes)
        self.output_shape = (None, num_classes)
        self.input_shape  = (None, 1, 28, 28)

    def load_state_dict(self, sd):
        self._net.load_state_dict(sd)

    def eval(self):
        self._net.eval()

    def predict(self, arr):
        import torch
        t = torch.tensor(arr.transpose(0, 3, 1, 2), dtype=torch.float32)
        with torch.no_grad():
            probs = torch.softmax(self._net(t)[0], dim=0).numpy()
        return [probs]


# ── Preprocessing ─────────────────────────────────────────────────────────────

def _center_and_crop(gray_image):
    """
    Crop tightly to the drawn pixels, add proportional padding, make square,
    and return. This mimics how EMNIST images are pre-processed — character
    centered and filling most of the frame — so the model sees what it was
    trained on.

    Without this, a small character drawn in a corner of the 280×280 canvas
    shrinks to a few barely-visible pixels when scaled to 28×28.
    """
    arr = np.array(gray_image)

    # Find rows and columns that have any bright pixel (threshold > 30/255)
    rows = np.any(arr > 30, axis=1)
    cols = np.any(arr > 30, axis=0)

    if not rows.any() or not cols.any():
        # Canvas is empty — return as-is
        return gray_image

    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]

    char_h = rmax - rmin + 1
    char_w = cmax - cmin + 1

    # Pad by 20% of the larger dimension so the character isn't edge-to-edge
    pad = max(int(max(char_h, char_w) * 0.2), 6)
    rmin = max(0, rmin - pad)
    rmax = min(arr.shape[0] - 1, rmax + pad)
    cmin = max(0, cmin - pad)
    cmax = min(arr.shape[1] - 1, cmax + pad)

    cropped = gray_image.crop((cmin, rmin, cmax + 1, rmax + 1))

    # Make square by placing the crop on a black square canvas
    cw, ch = cropped.size
    side   = max(cw, ch)
    square = Image.new('L', (side, side), 0)
    square.paste(cropped, ((side - cw) // 2, (side - ch) // 2))

    return square


# ── /predict/ ─────────────────────────────────────────────────────────────────

@csrf_exempt
@require_POST
def predict(request):
    model     = PredictorConfig.model
    label_map = PredictorConfig.label_map

    if model is None:
        return JsonResponse({'error': 'No model loaded. Please upload a model first.'}, status=503)

    try:
        body      = json.loads(request.body)
        img_b64   = body['image'].split(',')[1]
        img_bytes = base64.b64decode(img_b64)

        image = Image.open(io.BytesIO(img_bytes)).convert('RGBA')
        bg    = Image.new('RGBA', image.size, (0, 0, 0, 255))
        bg.paste(image, mask=image.split()[3])
        image = bg.convert('L')
        image = _center_and_crop(image)         # fix #1: center the character
        image = image.resize((28, 28), Image.LANCZOS)

        arr = np.array(image, dtype=np.float32) / 255.0

        # Fix #2: EMNIST images are stored transposed (90° CCW + mirror).
        # If your model was trained on raw EMNIST without correction, uncomment:
        # arr = np.transpose(arr)

        arr = arr.reshape(1, 28, 28, 1)

        if PredictorConfig.backend == 'keras':
            probs = model.predict(arr, verbose=0)[0]
        else:
            probs = model.predict(arr)[0]

        top_idx = np.argsort(probs)[::-1][:min(5, len(probs))]
        predictions = [
            {'char': label_map.get(int(i), '?'), 'prob': round(float(probs[i]) * 100, 2)}
            for i in top_idx
        ]
        return JsonResponse({'predictions': predictions})

    except Exception as e:
        return JsonResponse({'error': str(e)}, status=400)
