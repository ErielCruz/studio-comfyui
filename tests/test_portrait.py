"""Small regression checks without private photos or model downloads."""
import importlib,json,pathlib,sys,tempfile,types,os
import numpy as np
from PIL import Image

root=pathlib.Path(__file__).resolve().parents[1]
package=types.ModuleType('studio_portrait');package.__path__=[os.environ.get('STUDIO_PORTRAIT_SOURCE',str(root/'custom_nodes/studio_portrait'))];sys.modules['studio_portrait']=package
engine=importlib.import_module('studio_portrait.engine');exporter=importlib.import_module('studio_portrait.exporter')
rng=np.random.default_rng(20261103);photo=rng.random((48,64,3),dtype=np.float32)
none=engine.retouch(photo,None,[],np.zeros((48,64),bool),False,0.5,0.3,0.7)
assert np.array_equal(none['final'],photo) and none['report']['review_recommended']
zero=engine.retouch(photo,None,[{}],np.zeros((48,64),bool),True,0,0,0.7)
assert np.array_equal(zero['final'],photo) and not zero['report']['review_recommended']
print('PASS no-face and explicit-zero corrections retain all pixels exactly')
reference=np.full((48,64,3),0.4,np.float32)
heal=reference.copy();heal[15:20,20:25]=0.5
bm=np.zeros((48,64),np.float32);bm[15:20,20:25]=0.5
healed=reference*(1-bm[...,None])+heal*bm[...,None]
tone=np.minimum(healed+0.02,1)
sm=np.zeros_like(bm);sm[8:40,10:55]=0.75
final=tone*sm[...,None]+healed*(1-sm[...,None])
protected=(sm==0)&(bm==0);final[protected]=reference[protected]
report={'faces_detected':1,'review_recommended':False,'review_reasons':[]}
result={'reference':reference,'healed_layer':heal,'healed':healed,'tone_layer':tone,'final':final,'blemish_mask':bm,'tone_mask':sm,'protected':protected,'report':report}
with tempfile.TemporaryDirectory() as folder:
 destination,audit=exporter.export_bundle(result,folder,'portrait-test',{'test':'synthetic layered fixture'})
 assert audit['psd_max_channel_error']<=2 and audit['tiff_roundtrip'] and audit['protected_pixels_changed']==0
 assert not list(pathlib.Path(folder).rglob('*.partial'))
 assert json.loads((destination/'report.json').read_text())['status']=='PASS'
 try:exporter.export_bundle(result,folder,'../outside',{})
 except ValueError:pass
 else:raise AssertionError('Export escaped output root')
print('PASS 16-bit PSD layer composition, merged preview, TIFF pixels/profile, saved protected pixels, and path containment')

photo = np.full((160, 160, 3), .4, dtype=np.float32)
points = np.zeros((478, 2), dtype=np.float32)
points[[152, 168, 33, 133, 362, 263, 50, 280]] = [
    (80, 140), (80, 45), (36, 58), (66, 58), (94, 58), (124, 58), (48, 98), (112, 98)
]
skin = np.ones(photo.shape[:2], dtype=np.float32)
skin[:63] = 0
face = {'points': points, 'box': (0, 0, 160, 160), 'alpha': skin}
untouched = engine.retouch(photo, None, [face], skin == 0, False, 0, 0, .7)
engine.finish_portrait(untouched, [face])
assert untouched['final'][71, 51].mean() > photo[71, 51].mean()
assert untouched['final'][98, 48, 0] > photo[98, 48, 0]
assert np.array_equal(untouched['final'][:63], photo[:63])
assert np.array_equal(untouched['final'][0, 0], photo[0, 0])
with tempfile.TemporaryDirectory() as folder:
    _, audit = exporter.export_bundle(untouched, folder, 'portrait-finish-test', {})
    assert len(audit['psd_layers']) == 4
    assert audit['protected_pixels_changed'] == 0 and audit['psd_max_channel_error'] <= 2
print('PASS automatic under-eye lift, blush, protected pixels, and layered finish export')

skin = np.zeros(photo.shape[:2], dtype=np.float32)
skin[40:120, 40:120] = 1
dark = np.full_like(photo, .08)
dark[skin > 0] = [.37, .26, .17]
white = dark.copy()
white[skin == 0] = 1
exposure, gains = engine.subject_balance(dark, skin)
white_exposure, white_gains = engine.subject_balance(white, skin)
assert exposure > 0 and gains[0] < 1 and gains[2] > 1
assert exposure == white_exposure and np.array_equal(gains, white_gains)
assert np.array_equal(engine.subject_balance(white, np.zeros_like(skin))[1], np.ones(3))
print('PASS subject exposure and color corrections are independent of the backdrop')
