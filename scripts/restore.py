"""Restore an archive produced by snapshot.py into an empty directory."""
import argparse,json,pathlib,shutil,subprocess,tarfile

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive');p.add_argument('--home',default='/workspace/image-studio');p.add_argument('--skip-runtime',action='store_true',help='Restore config/models/photos and reinstall dependencies instead of reusing the virtual environment');a=p.parse_args();home=pathlib.Path(a.home).resolve()
 if home.exists() and any(home.iterdir()):raise SystemExit('Choose an empty destination. Existing installations are never overwritten.')
 home.mkdir(parents=True,exist_ok=True);stage=home/'.restore';stage.mkdir()
 with tarfile.open(a.archive) as archive:
  members=archive.getmembers();symlinks={m.name for m in members if m.issym()}
  for member in members:
   path=pathlib.PurePosixPath(member.name)
   if path.is_absolute() or '..' in path.parts:raise SystemExit('Unsafe archive path: '+member.name)
   if member.isdev() or member.isfifo():raise SystemExit('Unsupported archive entry: '+member.name)
   if any(str(parent) in symlinks for parent in path.parents):raise SystemExit('Archive writes through a symbolic link: '+member.name)
   if member.islnk():
    link=pathlib.PurePosixPath(member.linkname)
    if link.is_absolute() or '..' in link.parts:raise SystemExit('Unsafe hard link.')
  metadata=json.load(archive.extractfile('snapshot.json'))
  if a.skip_runtime:metadata['runtime']=False
  if metadata['runtime'] and str(home)!=metadata['original_home']:raise SystemExit('Prepared virtual environments require the original path: '+metadata['original_home'])
  # Only use snapshots you created and trust; validation rejects traversal and writes through symlinks.
  chosen=[m for m in members if not (a.skip_runtime and m.name.startswith('runtime/'))]
  archive.extractall(stage,members=chosen,filter='fully_trusted')
 for name in ['venv','ComfyUI','model-paths.yaml']:
  source=stage/'runtime'/name
  if source.exists():shutil.move(str(source),str(home/name))
 repo=home/'repo';shutil.move(str(stage/'repo'),str(repo))
 if (stage/'models').exists():shutil.move(str(stage/'models'),str(home/'models'))
 if (stage/'state').exists():shutil.move(str(stage/'state'),str(home/'restored-state'))
 if (stage/'photos').exists():shutil.move(str(stage/'photos'),str(home/'restored-photos'))
 print('Restored to',home)
 if metadata['runtime']:
  py=home/'venv/bin/python';subprocess.run([str(py),str(repo/'scripts/configure.py'),'--home',str(home)],check=True)
  if not metadata['models']:print('Download models first: '+str(py)+' '+str(repo/'scripts/download_models.py')+' --home '+str(home))
  print('Run: STUDIO_HOME='+str(home)+' bash '+str(repo/'scripts/start.sh'))
 else:print('Run: STUDIO_HOME='+str(home)+' bash '+str(repo/'scripts/install.sh'))

if __name__=='__main__':main()
