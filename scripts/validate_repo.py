"""Validate the supported workflow graphs, model pins and source files."""
import ast,json,pathlib,re

def main():
 root=pathlib.Path(__file__).resolve().parents[1]
 expected={'01_Background_Fast_4K.json','03_Portrait_Fast_4K.json','04_Portrait_Quality_4K.json','05_Photo_Preset_Looks.json'}
 assert {p.name for p in (root/'api').glob('*.json')}==expected
 assert {p.name for p in (root/'workflows').glob('*.json')}==expected
 for name in expected:
  g=json.loads((root/'api'/name).read_text());ui=json.loads((root/'workflows'/name).read_text());nodes={n['id']:n for n in ui['nodes']}
  assert len(nodes)==len(ui['nodes'])==len(g)
  assert g['10']['inputs']['image']=='starter-photo.png'
  for n in g.values():
   for v in n['inputs'].values():
    if isinstance(v,list) and len(v)==2:assert str(v[0]) in g
  for lid,source,slot,target,target_slot,kind in ui['links']:
   assert lid in nodes[source]['outputs'][slot]['links'] and nodes[target]['inputs'][target_slot]['link']==lid
   assert nodes[source]['outputs'][slot]['type']==kind
  if name.startswith('01_'):
   assert g['40']['class_type']=='StudioWhiteBackdrop' and g['40']['inputs']['mode']=='fast'
   assert g['40']['inputs']['white_level']==.985 and g['40']['inputs']['wrinkle_cleanup']==1.0
   assert g['40']['inputs']['extend_white']==['73',0] and g['73']['inputs']['subject_mask']==['21',0]
   assert g['12']['inputs']['auto_exposure'] is True
   assert g['72']['class_type']=='SAM3_Detect' and g['70']['inputs']['ckpt_name']=='sam3.1_multiplex_fp16.safetensors'
   assert {x['name'] for x in nodes[73]['inputs']} >= {'force_fill','protect'}
  elif name.startswith(('03_', '04_')):
   assert g['30']['class_type']=='StudioPortraitRetouch' and g['40']['class_type']=='StudioPortraitExport'
   assert g['30']['inputs']['mode']==('fast' if 'Fast' in name else 'quality')
   assert g['30']['inputs']['portrait_finish'] is True
  else:
   manifest=json.loads((root/'comfy-studio.json').read_text())
   presets=next(flow for flow in manifest['workflows'] if flow['id']=='photo-preset-looks')
   saves={key for key,node in g.items() if node['class_type']=='SaveImage'}
   assert len(saves)==5 and saves=={output['node_id'] for output in presets['outputs']}
 models=json.loads((root/'config/models.lock.json').read_text());assert len(models)==7
 for m in models:
  dest=pathlib.PurePosixPath(m['destination']);assert not dest.is_absolute() and '..' not in dest.parts
  assert m['bytes']>0 and re.fullmatch('[0-9a-f]{64}',m['sha256']) and m['workflows']
  if m.get('repo'):assert re.fullmatch('[0-9a-f]{40}',m['revision'])
  else:assert m['url'].startswith('https://')
 assert {r['name'] for r in json.loads((root/'config/repositories.lock.json').read_text())}=={'ComfyUI'}
 assert {p.name for p in (root/'custom_nodes').iterdir() if p.is_dir() and p.name!='__pycache__'}=={'studio_preserve4k','studio_portrait','studio_white'}
 for path in root.rglob('*'):
  if not path.is_file() or any(s in {'.git','__pycache__'} for s in path.relative_to(root).parts) or path.suffix.lower() in {'.jpg','.jpeg','.png'}:continue
  try:content=path.read_text(encoding='utf-8')
  except UnicodeDecodeError:raise AssertionError('Unexpected binary file: '+str(path))
  if path.suffix=='.py':ast.parse(content,filename=str(path))
  assert not re.search(r'hf_[A-Za-z0-9]{20,}',content),'Possible token in '+str(path)
  assert ('-----BEGIN OPENSSH'+' PRIVATE KEY-----') not in content,'Private key in '+str(path)
 print('PASS: workflow pairs, selected model pins, source syntax and secret scan.')
if __name__=='__main__':main()
