"""Run a background preset and verify the protected pixels in the saved PNG."""
import argparse,json,pathlib,time,urllib.request,uuid,subprocess,sys
from urllib.parse import urlencode
import numpy as np
from PIL import Image
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',choices=['fast','portrait-fast','portrait-quality'],default='fast');p.add_argument('--url',default='http://127.0.0.1:8188')
 source=p.add_mutually_exclusive_group(required=True);source.add_argument('--image',help='Local photo to upload');source.add_argument('--input-name',help='Existing server input filename');source.add_argument('--folder',help='Process every supported photo in a local folder sequentially')
 p.add_argument('--exposure',type=float,help='Manual exposure offset in EV for background mode');p.add_argument('--no-auto-exposure',action='store_true');p.add_argument('--output',default='results');p.add_argument('--timeout',type=int,default=3600);a=p.parse_args()
 if a.folder:
  photos=sorted(p for p in pathlib.Path(a.folder).iterdir() if p.is_file() and p.suffix.lower() in {'.jpg','.jpeg','.png','.webp','.tif','.tiff','.bmp'})
  if not photos:raise SystemExit('No supported photos in the selected folder')
  out=pathlib.Path(a.output);out.mkdir(parents=True,exist_ok=True);jobs=[]
  for photo in photos:
   command=[sys.executable,__file__,'--mode',a.mode,'--url',a.url,'--image',str(photo),'--output',a.output,'--timeout',str(a.timeout)]
   if a.exposure is not None:command+=['--exposure',str(a.exposure)]
   if a.no_auto_exposure:command+=['--no-auto-exposure']
   completed=subprocess.run(command);jobs.append({'source':photo.name,'returncode':completed.returncode})
  manifest=out/('batch-'+uuid.uuid4().hex+'.json');manifest.write_text(json.dumps(jobs,indent=2));print('Batch manifest',manifest)
  raise SystemExit(1 if any(j['returncode'] for j in jobs) else 0)
 portrait=a.mode.startswith('portrait-')
 if portrait and (a.exposure is not None or a.no_auto_exposure):raise SystemExit('Exposure options apply to the background workflow only')
 if a.exposure is not None and not -2 <= a.exposure <= 2:raise SystemExit('Exposure offset must be between -2 and 2 EV')
 root=pathlib.Path(__file__).resolve().parents[1]
 names={'fast':'01_Background_Fast_4K.json','portrait-fast':'03_Portrait_Fast_4K.json','portrait-quality':'04_Portrait_Quality_4K.json'};name=names[a.mode]
 graph=json.loads((root/'api'/name).read_text());workflow=json.loads((root/'workflows'/name).read_text());client=uuid.uuid4().hex
 def api(path,data=None):
  req=urllib.request.Request(a.url+path,data=None if data is None else json.dumps(data).encode(),headers={'Content-Type':'application/json'})
  with urllib.request.urlopen(req,timeout=120) as response:return json.load(response)
 image=a.input_name
 if a.image:
  photo=pathlib.Path(a.image);boundary=uuid.uuid4().hex;filename=uuid.uuid4().hex+photo.suffix
  body=(f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{filename}"\r\nContent-Type: application/octet-stream\r\n\r\n').encode()+photo.read_bytes()+f'\r\n--{boundary}--\r\n'.encode()
  req=urllib.request.Request(a.url+'/upload/image',data=body,headers={'Content-Type':'multipart/form-data; boundary='+boundary})
  with urllib.request.urlopen(req,timeout=120) as response:uploaded=json.load(response)
  image='/'.join(filter(None,[uploaded.get('subfolder'),uploaded['name']]))
 graph['10']['inputs']['image']=image
 if not portrait:
  if a.exposure is not None:graph['12']['inputs']['exposure_ev']=a.exposure
  if a.no_auto_exposure:graph['12']['inputs']['auto_exposure']=False
 for n in workflow['nodes']:
  if n['id']==10:n['widgets_values'][0]=image
  if not portrait and n['id']==12:
   if a.exposure is not None:n['widgets_values'][0]=a.exposure
   if a.no_auto_exposure:n['widgets_values'][-1]=False
 job=api('/prompt',{'prompt':graph,'client_id':client,'extra_data':{'extra_pnginfo':{'workflow':workflow}}});pid=job['prompt_id'];print('Queued',a.mode,pid,flush=True);deadline=time.monotonic()+a.timeout
 while time.monotonic()<deadline:
  result=api('/history/'+pid).get(pid)
  if result:
   if result['status']['status_str']=='error':raise SystemExit(json.dumps(result['status']))
   if result['status'].get('completed'):break
  time.sleep(2)
 else:raise SystemExit('Timed out; inspect the queue before retrying. The server job may still be running.')
 out=pathlib.Path(a.output)
 if portrait:
  destination=out/(a.mode+'-'+pid);destination.mkdir(parents=True,exist_ok=True)
  outputs=result['outputs']['40']
  for item in outputs.get('images',[])+outputs.get('files',[]):
   filename=item['filename']
   if pathlib.Path(filename).name!=filename:raise SystemExit('Unsafe export filename')
   target=destination/filename
   with urllib.request.urlopen(a.url+'/view?'+urlencode({k:item[k] for k in ['filename','subfolder','type']}),timeout=120) as response:target.write_bytes(response.read())
  report=json.loads((destination/'report.json').read_text())
  if report['protected_pixels_changed'] or not report['tiff_roundtrip'] or not report['psd_structural_roundtrip']:raise SystemExit('Portrait export verification failed')
  print(json.dumps({'status':report['status'],'mode':a.mode,'directory':str(destination),'review_reasons':report['review_reasons']}));return
 audit=out/'verification'/pid;audit.mkdir(parents=True,exist_ok=True)
 def download(node,folder):
  item=result['outputs'][str(node)]['images'][0];target=folder/item['filename']
  if target.exists():target=folder/(pid+'_'+item['filename'])
  with urllib.request.urlopen(a.url+'/view?'+urlencode({k:item[k] for k in ['filename','subfolder','type']}),timeout=120) as response:target.write_bytes(response.read())
  return target
 final=download(50,out);ref=download(51,audit);core=download(55,audit)
 original=np.asarray(Image.open(ref).convert('RGB'));image=np.asarray(Image.open(final).convert('RGB'));mask=np.asarray(Image.open(core).convert('L'))==255
 assert image.shape==original.shape and mask.shape==original.shape[:2] and mask.any(),'Invalid reference, result, or protected mask'
 diff=np.abs(image.astype(np.int16)-original.astype(np.int16));changed=int(np.any(diff[mask]!=0,axis=-1).sum())
 report={'prompt_id':pid,'mode':a.mode,'dimensions':[image.shape[1],image.shape[0]],'protected_pixels':int(mask.sum()),'changed_pixels':changed,'maximum_channel_error':int(diff[mask].max()),'status':'PASS' if changed==0 else 'FAIL','execution_seconds':next((m[1]['timestamp'] for m in result['status']['messages'] if m[0]=='execution_success'),0)/1000-next((m[1]['timestamp'] for m in result['status']['messages'] if m[0]=='execution_start'),0)/1000}
 (audit/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
 if changed:raise SystemExit('Protected pixels differ; see '+str(audit))
 print('Saved',final,flush=True)
if __name__=='__main__':main()
