"""Make a portable config backup or a same-path prepared-runtime snapshot."""
import argparse,json,os,pathlib,tarfile,urllib.request

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('destination');p.add_argument('--models',action='store_true');p.add_argument('--runtime',action='store_true');p.add_argument('--photos',action='store_true');a=p.parse_args()
 home=pathlib.Path(os.environ.get('STUDIO_HOME','/workspace/image-studio')).resolve();repo=pathlib.Path(__file__).resolve().parents[1];dest=pathlib.Path(a.destination).resolve()
 if dest.exists():raise SystemExit('Choose a new backup filename; existing backups are preserved.')
 if dest.is_relative_to(home) or dest.is_relative_to(repo):raise SystemExit('Write the backup outside the studio and repository directories.')
 try:
  port=os.environ.get('STUDIO_PORT','8188');q=json.load(urllib.request.urlopen(f'http://127.0.0.1:{port}/queue',timeout=3))
 except OSError:q=None
 if q and (q['queue_running'] or q['queue_pending']):raise SystemExit('Wait until the queue is empty before taking a consistent snapshot.')
 excluded={'.git','__pycache__','.env','.connection.json','cache','logs'}
 def clean(info):
  parts=pathlib.PurePosixPath(info.name).parts
  if any(x in excluded for x in parts) or any(x in {'token','stored_tokens'} for x in parts):return None
  return info
 dest.parent.mkdir(parents=True,exist_ok=True)
 with tarfile.open(dest,'w') as archive:
  archive.add(repo,arcname='repo',filter=clean)
  config=home/'ComfyUI/user/default/workflows'
  if config.exists():archive.add(config,arcname='state/workflows',filter=clean)
  if a.models:
   for model in json.loads((repo/'config/models.lock.json').read_text()):
    source=home/'models'/model['destination']
    if source.is_file():archive.add(source,arcname='models/'+model['destination'],filter=clean)
  if a.photos:
   for name in ['input','output']:
    archive.add(home/'ComfyUI'/name,arcname='photos/'+name,filter=clean)
  if a.runtime:
   archive.add(home/'venv',arcname='runtime/venv',filter=clean)
   def runtime_filter(info):
    parts=pathlib.PurePosixPath(info.name).parts
    if any(x in {'input','output','models','user'} for x in parts[2:]):return None
    return clean(info)
   archive.add(home/'ComfyUI',arcname='runtime/ComfyUI',filter=runtime_filter)
   archive.add(home/'model-paths.yaml',arcname='runtime/model-paths.yaml')
  note=json.dumps({'original_home':str(home),'runtime':a.runtime,'models':a.models,'photos':a.photos},indent=2).encode()
  import io
  info=tarfile.TarInfo('snapshot.json');info.size=len(note);archive.addfile(info,io.BytesIO(note))
 print('Saved',dest,'(',dest.stat().st_size,'bytes). Copy this off the pod before deleting it.')

if __name__=='__main__':main()
