"""Fetch ComfyUI at the tested revisions without overwriting checkouts."""
import argparse,json,pathlib,subprocess
def main():
 p=argparse.ArgumentParser();p.add_argument('--home',required=True);a=p.parse_args()
 root=pathlib.Path(__file__).resolve().parents[1];home=pathlib.Path(a.home)
 for repo in json.loads((root/'config/repositories.lock.json').read_text()):
  dest=home/'ComfyUI' if repo['name']=='ComfyUI' else home/'ComfyUI/custom_nodes'/repo['name']
  def git(*args):return subprocess.check_output(['git','-c','safe.directory='+str(dest.resolve()),'-C',str(dest),*args],text=True).strip()
  if (dest/'.git').exists():
   if git('rev-parse','HEAD')!=repo['commit']:raise SystemExit(f'{dest} has a different commit. Use a fresh STUDIO_HOME; nothing was overwritten.')
  else:
   if dest.exists():raise SystemExit(f'Refusing to overwrite {dest}')
   dest.mkdir(parents=True);subprocess.run(['git','init','-q',str(dest)],check=True)
   git('remote','add','origin',repo['url']);git('fetch','--depth','1','origin',repo['commit']);git('checkout','--detach','FETCH_HEAD')
 print('Pinned ComfyUI loader ready.')
if __name__=='__main__':main()
