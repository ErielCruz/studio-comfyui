"""Compare saved PNGs: python verify_pixels.py reference.png final.png protected_core.png"""
import argparse
import json
import numpy as np
from PIL import Image

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('reference');p.add_argument('final');p.add_argument('protected_core')
a=p.parse_args()
ref=np.asarray(Image.open(a.reference).convert('RGB'))
out=np.asarray(Image.open(a.final).convert('RGB'))
core=np.asarray(Image.open(a.protected_core).convert('L'))==255
if ref.shape!=out.shape or core.shape!=ref.shape[:2]:
    raise SystemExit('FAIL: images and mask have different canvas dimensions')
if not core.any(): raise SystemExit('FAIL: protected core is empty')
diff=np.abs(out.astype(np.int16)-ref.astype(np.int16))
changed=int(np.any(diff[core]!=0,axis=-1).sum())
print(json.dumps({'protected_pixels':int(core.sum()),'changed_pixels':changed,
                 'maximum_channel_error':int(diff[core].max()),'status':'PASS' if changed==0 else 'FAIL'},indent=2))
raise SystemExit(1 if changed else 0)
