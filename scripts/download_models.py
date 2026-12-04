"""Download only the pinned models used by the selected workflows."""
import argparse,concurrent.futures,hashlib,json,os,pathlib,shutil,urllib.request
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workflow',action='append',choices=['background','portrait-fast','portrait-quality','photo-preset-looks']);p.add_argument('--home',default=os.environ.get('STUDIO_HOME','/workspace/image-studio'));p.add_argument('--verify',action='store_true');p.add_argument('--workers',type=int,default=2);a=p.parse_args()
 home=pathlib.Path(a.home);dest=home/'models';dest.mkdir(parents=True,exist_ok=True)
 os.environ.setdefault('HF_HOME',str(home/'cache/huggingface'));os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
 from huggingface_hub import hf_hub_download,get_token
 token=get_token()
 models=json.loads((pathlib.Path(__file__).resolve().parents[1]/'config/models.lock.json').read_text());selected=set(a.workflow or ['background','portrait-fast','portrait-quality','photo-preset-looks'])
 # The preset-looks workflow shares the portrait models.
 if 'photo-preset-looks' in selected:selected.add('portrait-fast')
 models=[m for m in models if selected.intersection(m['workflows'])]
 def ready(m):
  p=dest/m['destination'];return p.is_file() and p.stat().st_size==m['bytes']
 missing=sum(m['bytes'] for m in models if not ready(m))
 print(f'Required model set: {sum(m["bytes"] for m in models)/1e9:.2f} GB; missing {missing/1e9:.2f} GB.',flush=True)
 if shutil.disk_usage(dest).free<missing+2*2**30:raise SystemExit('Insufficient free disk space for the model set and working files.')
 def download(m):
  target=dest/m['destination'];target.parent.mkdir(parents=True,exist_ok=True)
  if not ready(m):
   print('Downloading',m['destination'],flush=True)
   if m.get('repo'):
    cached=pathlib.Path(hf_hub_download(m['repo'],m['file'],revision=m['revision'],local_dir=dest,token=token))
    if cached!=target:cached.replace(target)
   else:
    partial=target.with_suffix(target.suffix+'.partial');urllib.request.urlretrieve(m['url'],partial);partial.replace(target)
  if target.stat().st_size!=m['bytes']:raise RuntimeError('Size mismatch: '+str(target))
  if a.verify:
   digest=hashlib.sha256()
   with target.open('rb') as f:
    for chunk in iter(lambda:f.read(8*1024*1024),b''):digest.update(chunk)
   if digest.hexdigest()!=m['sha256']:raise RuntimeError('SHA256 mismatch: '+str(target))
  print('Ready',m['destination'],flush=True)
 with concurrent.futures.ThreadPoolExecutor(max_workers=max(1,a.workers)) as pool:list(pool.map(download,models))
if __name__=='__main__':main()
