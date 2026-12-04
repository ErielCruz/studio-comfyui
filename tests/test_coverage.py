"""Safety checks for painted overrides and missing segmentation."""
import os,pathlib,sys
import torch
home=pathlib.Path(os.environ.get('STUDIO_HOME','/workspace/image-studio'))
sys.path.insert(0,str(home/'ComfyUI'))
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from custom_nodes.studio_white import StudioCoverageFill
n=StudioCoverageFill();c=torch.ones((1,9,9));s=torch.zeros_like(c);s[0,4,4]=1
force=torch.ones_like(c);protect=torch.zeros_like(c);protect[0,1,1]=1
out=n.run(c,s,1,0,force,protect)[0]
assert out[0,4,4]==0 and out[0,4,5]==0 and out[0,1,1]==0 and out[0,0,0]==1
for bad_c,bad_s in [(torch.zeros_like(c),s),(c,torch.zeros_like(s))]:
 try:n.run(bad_c,bad_s,1,0)
 except ValueError:pass
 else:raise AssertionError('Empty segmentation must fail closed')
print('PASS: editable mask precedence and empty segmentation protection')
