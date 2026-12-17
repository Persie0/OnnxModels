from pathlib import Path
import base64
import hashlib
import zlib
import sys

import numpy as np
import tensorflow as tf


from verify import make_input

model = 'block.tflite'
out = Path('recalibrated')
out.mkdir(exist_ok=True)
interpreter = tf.lite.Interpreter(model_path=model, num_threads=1, experimental_preserve_all_tensors=True)
interpreter.allocate_tensors()
detail = interpreter.get_input_details()[0]
inputs = make_input(8)
assert tuple(detail['shape']) == inputs.shape, (detail['shape'], inputs.shape)
interpreter.set_tensor(detail['index'], inputs)
interpreter.invoke()
H = interpreter.get_tensor(655)
assert H.shape == (1, 7, 16, 512), H.shape
assert np.isfinite(H).all() and np.any(H != 0)
H.tofile(out / 'H.bin')
flat = H.reshape(-1, 512)
scale = np.max(np.abs(flat))
assert scale > 0
quant = np.clip(np.rint(flat * 100 / scale), -100, 100).astype(np.int8)
encoded = base64.b64encode(zlib.compress(quant.tobytes())).decode('ascii')
(out / 'calibration.txt').write_text(encoded + '\n', encoding='ascii')
print('shape:', H.shape)
for name in ('H.bin', 'calibration.txt'):
    data = (out / name).read_bytes()
    print(f'{name}: {out / name} sha256={hashlib.sha256(data).hexdigest()} bytes={len(data)}')
