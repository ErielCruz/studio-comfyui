"""Verify selective installs preserve previously installed workflow presets."""
import json,pathlib,subprocess,sys,tempfile
root=pathlib.Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as d:
 home=pathlib.Path(d);(home/'ComfyUI/custom_nodes').mkdir(parents=True)
 def configure(*names):
  args=[sys.executable,str(root/'scripts/configure.py'),'--home',d]
  for n in names:args+=['--workflow',n]
  subprocess.run(args,check=True,stdout=subprocess.DEVNULL)
 configure('background')
 w=home/'ComfyUI/user/default/workflows'
 assert {p.name for p in w.glob('*.json')}=={'01_Background_Fast_4K.json'}
 assert (home/'ComfyUI/custom_nodes/studio_white').is_dir() and not (home/'ComfyUI/custom_nodes/studio_portrait').exists()
 configure('portrait-fast')
 assert {p.name for p in w.glob('*.json')}=={'01_Background_Fast_4K.json','03_Portrait_Fast_4K.json'}
 configure('portrait-quality')
 assert {p.name for p in w.glob('*.json')}=={'01_Background_Fast_4K.json','03_Portrait_Fast_4K.json','04_Portrait_Quality_4K.json'}
 m=json.loads((root/'config/models.lock.json').read_text())
 assert len([x for x in m if 'background' in x['workflows']])==2
 assert len([x for x in m if 'portrait-fast' in x['workflows']])==4
 assert all(('portrait-fast' in x['workflows'])==('portrait-quality' in x['workflows']) for x in m)
 print('PASS: selective installation, additive presets and model groups')
