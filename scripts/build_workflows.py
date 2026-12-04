"""Rebuild the white-backdrop visual workflow from their API graphs and live node schemas."""
import argparse,json,pathlib,urllib.request

POSITIONS={
 '10':(0,0),'11':(0,370),'20':(0,650),'21':(0,850),'22':(0,1050),
 '12':(400,0),'13':(400,250),'23':(400,550),'24':(400,750),'25':(400,1030),'26':(400,1210),'27':(400,1400),
 '1':(800,0),'2':(800,210),'3':(800,470),'4':(1200,0),'5':(1200,410),'6':(1200,570),'30':(1200,800),
 '31':(1600,0),'32':(1600,430),'70':(2000,650),'28':(2400,0),'40':(2400,650),'29':(2400,1050),'54':(2400,1200),
 '59':(1900,1250),'71':(380,1000),'58':(1520,1100),'72':(760,1000),'73':(1140,1000),'74':(1140,1300),'75':(1520,1500),'50':(2800,0),'51':(2800,600),'52':(3200,0),'53':(3200,600),'55':(2800,1200),'56':(800,1210),'57':(800,1400)}

def build(graph,info,mode):
 nodes=[];byid={};links=[]
 titles={'10':'1. UPLOAD YOUR PHOTO','22':'Shared generation matte — keeps Fast shadows','26':'Paint beneath the subject edge','27':'WHITE = replace background','28':mode.title()+' final matte — original core stays exact','31':'Shared Fast background / 16 steps','70':'Remove AI hair / fingers around original silhouette','40':'FINAL: copy protected original pixels LAST','51':'4K reference for pixel verification','55':'WHITE = pixel-identical original interior'}
 for order,(key,n) in enumerate(graph.items()):
  spec=info[n['class_type']];inputs={**spec['input'].get('required',{}),**spec['input'].get('optional',{})};ports=[];widgets=[]
  for name,definition in inputs.items():
   if name not in n['inputs']:continue
   value=n['inputs'][name];typ=definition[0];opts=definition[1] if len(definition)>1 else {}
   primitive=isinstance(typ,list) or typ in ['COMBO','INT','FLOAT','STRING','BOOLEAN']
   linked=isinstance(value,list) and len(value)==2 and str(value[0]) in graph and isinstance(value[1],int)
   if linked:
    port={'name':name,'type':'COMBO' if isinstance(typ,list) else typ,'link':None}
    if primitive:port['widget']={'name':name}
    ports.append(port)
   if primitive:
    widgets.append((typ[0] if isinstance(typ,list) else opts.get('default',0)) if linked else value)
    if isinstance(opts,dict) and opts.get('control_after_generate'):widgets.append('fixed')
  if n['class_type']=='KSampler' and 'fixed' not in widgets:widgets.insert(1,'fixed')
  outputs=[{'name':name,'type':typ,'links':[],'slot_index':i} for i,(name,typ) in enumerate(zip(spec.get('output_name',spec['output']),spec['output']))]
  node={'id':int(key),'type':n['class_type'],'pos':list(POSITIONS[key]),'size':[340,310 if key=='4' else 260 if key in ['22','28'] else 220],
        'flags':{},'order':order,'mode':0,'inputs':ports,'outputs':outputs,'properties':{'Node name for S&R':n['class_type']},'widgets_values':widgets}
  if key == '73':node['inputs'] += [{'name':'force_fill','type':'MASK','link':None},{'name':'protect','type':'MASK','link':None}]
  if key in {'10','12','72','73','40','50','75'}:node['title']={'10':'1. UPLOAD YOUR PHOTO','12':'Exposure and white balance','72':'Detect photographed backdrop','73':'Propose fill — optional painted masks','40':'Clean backdrop and preserve shadows','50':'Final result','75':'Review proposed fill mask'}[key]
  nodes.append(node);byid[key]=node
 for key,n in graph.items():
  for slot,port in enumerate(byid[key]['inputs']):

   if port['name'] not in n['inputs']:continue
   source=n['inputs'][port['name']];source_key=str(source[0]);source_slot=source[1];lid=len(links)+1
   port['link']=lid;typ=byid[source_key]['outputs'][source_slot]['type']
   links.append([lid,int(source_key),source_slot,int(key),slot,typ]);byid[source_key]['outputs'][source_slot]['links'].append(lid)
 groups=[
  {'title':'1 — Original reference / shared background matte','bounding':[-30,-50,390,1450],'color':'#3f789e','font_size':24,'flags':{}},
  {'title':'2 — Shared background edit mask','bounding':[370,-50,390,1660],'color':'#3f789e','font_size':24,'flags':{}},
  {'title':'3 — Fast background and shadows (same in both modes)','bounding':[770,-50,1190,1660],'color':'#6a8550','font_size':24,'flags':{}},
  {'title':'4 — Repair generated anatomy','bounding':[1970,570,390,650],'color':'#83546f','font_size':24,'flags':{}},
  {'title':'5 — '+mode.title()+' final matte / exact original composite','bounding':[2370,-50,1210,1550],'color':'#976b44','font_size':24,'flags':{}}]
 return {'last_node_id':max(int(k) for k in graph),'last_link_id':len(links),'nodes':nodes,'links':links,'groups':groups,'config':{},'extra':{'ds':{'scale':0.55,'offset':[90,110]}},'version':0.4}

def main():
 p=argparse.ArgumentParser();p.add_argument('--url',default='http://127.0.0.1:8188');a=p.parse_args()
 info=json.load(urllib.request.urlopen(a.url+'/object_info',timeout=30));root=pathlib.Path(__file__).resolve().parents[1]
 for path in [root/'api/01_Background_Fast_4K.json']:
  mode='quality' if 'Quality' in path.name else 'fast';g=json.loads(path.read_text())
  ui=build(g,info,mode);ui['groups']=[]
  (root/'workflows'/path.name).write_text(json.dumps(ui,indent=2)+'\n')
  print('Built',path.name)
if __name__=='__main__':main()
