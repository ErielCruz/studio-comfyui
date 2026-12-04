"""Install the subject-preservation extension and the selected workflows."""
import argparse,json,pathlib,shutil,time
PRESETS={'background':'01_Background_Fast_4K.json','portrait-fast':'03_Portrait_Fast_4K.json','portrait-quality':'04_Portrait_Quality_4K.json','photo-preset-looks':'05_Photo_Preset_Looks.json'}
NAMES=list(PRESETS.values())
def main():
 p=argparse.ArgumentParser();p.add_argument('--home',required=True);p.add_argument('--workflow',action='append',choices=list(PRESETS));p.add_argument('--replace-workflows',action='store_true');p.add_argument('--clean-workflows',action='store_true');a=p.parse_args()
 selected=a.workflow or list(PRESETS); chosen=[PRESETS[x] for x in selected]
 repo=pathlib.Path(__file__).resolve().parents[1];home=pathlib.Path(a.home).resolve();comfy=home/'ComfyUI'
 for name in ['studio_preserve4k']+(['studio_white'] if 'background' in selected else [])+(['studio_portrait'] if any(x.startswith('portrait-') or x == 'photo-preset-looks' for x in selected) else []):
  shutil.copytree(repo/'custom_nodes'/name,comfy/'custom_nodes'/name,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
 workflows=comfy/'user/default/workflows';workflows.mkdir(parents=True,exist_ok=True)
 restored=home/'restored-state'
 for name in chosen:
  source=restored/'workflows'/name
  if source.exists() and not (workflows/name).exists():shutil.copy2(source,workflows/name)
 for name in ['input','output']:
  source=home/'restored-photos'/name
  if source.exists():shutil.copytree(source,comfy/name,dirs_exist_ok=True)
 backup=home/'backups'/('workflows-'+str(time.time_ns()))
 if a.clean_workflows:
  for path in list(workflows.rglob('*')):
   if path.is_file() and path not in [workflows/n for n in NAMES]:
    target=backup/path.relative_to(workflows);target.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(path),str(target))
  for path in sorted(workflows.rglob('*'),reverse=True):
   if path.is_dir() and not any(path.iterdir()):path.rmdir()
 for name in chosen:
  target=workflows/name
  if target.exists() and not a.replace_workflows:continue
  if target.exists():backup.mkdir(parents=True,exist_ok=True);shutil.copy2(target,backup/name)
  shutil.copy2(repo/'workflows'/name,target)
 categories=['checkpoints','background_removal','portrait']
 for category in categories:(home/'models'/category).mkdir(parents=True,exist_ok=True)
 (home/'model-paths.yaml').write_text('studio:\n    base_path: '+json.dumps(str(home/'models'))+'\n'+''.join('    '+k+': '+k+'\n' for k in categories))
 from PIL import Image,ImageDraw
 placeholder=comfy/'input/starter-photo.png';placeholder.parent.mkdir(exist_ok=True)
 if not placeholder.exists():
  image=Image.new('RGB',(900,1350),(225,228,230));ImageDraw.Draw(image).text((170,650),'UPLOAD YOUR PHOTO BEFORE RUNNING',fill=(30,45,60));image.save(placeholder)
 for name in ['restored-state','restored-photos']:
  path=home/name
  if path.exists():path.rename(home/(name+'.applied-'+str(time.time_ns())))
 print('Installed workflows:', ', '.join(selected), '; existing edits are preserved.')
 if backup.exists():print('Previous workflows archived at',backup)
if __name__=='__main__':main()
