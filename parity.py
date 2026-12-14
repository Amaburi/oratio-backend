"""Compare the service against the original 90 fyat segments, never mdpa."""
import argparse
import gc
import os
from pathlib import Path
import sys
import numpy as np

from app.audio import prepare
from app.h1 import load


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path, help='Trusted TA folder with Uji_Final_INESCO')
    root = parser.parse_args().root.resolve()
    sys.path.insert(0, str(root/'Uji_Final_INESCO'))
    import ukur
    import torch
    device = os.getenv('DEVICE') or ('mps' if torch.backends.mps.is_available() else 'cpu')
    local = os.getenv('HUBERT_DIR')
    _, _, clips = ukur.inputs(root)
    pcm = [np.clip(np.rint(x*32768.),-32768,32767).astype('<i2') for x in clips]
    ref = ukur.predictor(root,'H1',42,device,Path(local) if local else None)
    with torch.inference_mode():
        original = np.stack([ref(x) for x in clips])
        same = np.stack([ref(x.astype(np.float32)/32768) for x in pcm])
    del ref
    gc.collect()
    run = load(root/'inesco_HuBERT/H1_42.pt')
    actual = []
    for x in pcm:
        z,reason = prepare(x.tobytes())
        if reason:
            raise ValueError('Signal gate on validation clip: '+reason)
        actual.append(run(z)[0])
    actual = np.array(actual)
    for label, expected in [('original float',original), ('same PCM',same)]:
        print(label, 'n=',len(actual),'max_abs=',np.abs(expected-actual).max(),
              'class_agreement=',(actual.argmax(1)==expected.argmax(1)).mean())
    if (len(actual)!=90 or not np.allclose(same,actual,rtol=0,atol=1e-4)
            or not np.array_equal(same.argmax(1), actual.argmax(1))):
        raise SystemExit('Review parity before integration')


if __name__ == '__main__':
    main()
