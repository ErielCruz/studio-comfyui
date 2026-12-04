"""Check the live ComfyUI installation and selected workflow/model sets."""
import argparse,json,pathlib,urllib.request,os
def main():
 p=argparse.ArgumentParser();p.add_argument('--workflow',action='append',choices=['background','portrait-fast','portrait-quality']);p.add_argument('--url',default='http://127.0.0.1:8188');p.add_argument('--home',default=os.environ.get('STUDIO_HOME','/workspace/image-studio'));a=p.parse_args()
 def get(path):return json.load(urllib.request.urlopen(a.url+path,timeout=30))
 stats=get('/system_stats');nodes=get('/object_info');root=pathlib.Path(__file__).resolve().parents[1]
 selected=set(a.workflow or ['background','portrait-fast','portrait-quality']);names={'background':'01_Background_Fast_4K.json','portrait-fast':'03_Portrait_Fast_4K.json','portrait-quality':'04_Portrait_Quality_4K.json'}
 for path in [root/'api'/names[x] for x in sorted(selected)]:
  g=json.loads(path.read_text())
  for n in g.values():assert n['class_type'] in nodes,'Missing node: '+n['class_type']
  for n in g.values():
   for field in ('ckpt_name','bg_removal_name'):
    if field not in n['inputs']:continue
    spec=nodes[n['class_type']]['input']['required'][field];options=spec[0] if isinstance(spec[0],list) else spec[1]['options']
    assert n['inputs'][field] in options,'Missing model: '+n['inputs'][field]
 for model in json.loads((root/'config/models.lock.json').read_text()):
  if not selected.intersection(model['workflows']):continue
  path=pathlib.Path(a.home)/'models'/model['destination']
  assert path.is_file() and path.stat().st_size==model['bytes'],'Missing or incomplete model: '+str(path)
 with urllib.request.urlopen(a.url+'/',timeout=20) as response:assert response.status==200
 print('PASS: native ComfyUI, selected graphs, required nodes and model files.',stats['devices'][0]['name'])
if __name__=='__main__':main()
