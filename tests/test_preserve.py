import ast, pathlib, numpy as np, cv2
from scipy.ndimage import distance_transform_edt
from scipy import sparse
from scipy.sparse.linalg import spsolve
p=(pathlib.Path(__file__).resolve().parents[1]/'custom_nodes/studio_preserve4k/__init__.py'
   if __file__ != '<stdin>' else pathlib.Path('/workspace/image-studio/ComfyUI/custom_nodes/studio_preserve4k/__init__.py'))
tree=ast.parse(p.read_text())
env={'np':np,'cv2':cv2,'distance_transform_edt':distance_transform_edt,'sparse':sparse,'spsolve':spsolve}
for n in tree.body:
    if isinstance(n,ast.FunctionDef) and n.name in ['composite','refine_matte','clean_plate','closed_form_alpha']:
        exec(compile(ast.Module(body=[n],type_ignores=[]),str(p),'exec'),env)
composite,refine=env['composite'],env['refine_matte']
rng=np.random.default_rng(81234)
src=rng.random((64,48,3),dtype=np.float32)
plate=np.full((32,25,3),0.8,np.float32)
alpha=np.zeros((64,48),np.float32);alpha[12:52,12:36]=1;alpha[11,12:36]=0.5
core=alpha==1
out,bg=composite(src,plate,alpha,core,1.0)
assert out.shape==src.shape
assert np.array_equal(out[core],src[core])
assert np.array_equal((out[core]*255).astype(np.uint8),(src[core]*255).astype(np.uint8))
assert np.array_equal(out[alpha==0],bg[alpha==0])
assert not np.shares_memory(out,src)
print('PASS: exact float and saved-byte subject core; plate-only resize; untouched source; exact background outside matte')
# A known soft edge against an old white background must lose its pale halo.
alpha=np.zeros((32,32),np.float32);alpha[8:24,8:24]=1;alpha[7,8:24]=0.5
core=alpha==1
src=np.full((32,32,3),0.9,np.float32);src[core]=0.2;src[7,8:24]=0.55
bg=np.full_like(src,0.1)
out,_=composite(src,bg,alpha,core,1)
assert np.allclose(out[7,10],0.15,atol=1e-6),out[7,10]
assert np.array_equal(out[core],src[core])
print('PASS: known contaminated edge reconstructed to expected 0.15, core remains exact')
raw=np.zeros((32,32),np.float32);raw[8:24,8:24]=0.999
ref=np.full((32,32,3),0.9,np.float32);ref[8:24,8:24]=0.2
a,c=refine(ref,raw,2,0.98)
assert np.all(a[c]==1) and np.all(a[:4]==0) and c[16,16]
print('PASS: refined alpha has exact opaque core and empty outer background')
src=np.full((128,96,3),0.8,np.float32)
mask=np.zeros((128,96),np.float32);mask[30:95,30:65]=1
src[30:95,30:65]=0.2
src[32:40,65:70]=0.2
fixed=env['clean_plate'](src,mask,16,8)
assert np.abs(fixed[34:38,66:69]-0.8).max()<0.03
assert np.array_equal(fixed[0,0],src[0,0])
print('PASS: protruding generated anatomy removed; distant backdrop left unchanged')
src=np.full((320,512,3),0.8,np.float32)
mask=np.zeros((320,512),np.float32);mask[50:240,100:200]=1
src[50:240,100:200]=0.2;src[55:75,315:330]=0.2
narrow=env['clean_plate'](src,mask,96,20)
wide=env['clean_plate'](src,mask,192,20)
assert np.allclose(narrow[60,325],0.2,atol=0.01)
assert np.allclose(wide[60,325],0.8,atol=0.03)
print('PASS: higher-resolution anatomy beyond the former 96-pixel collar is removed by the 192-pixel collar')
xx=np.arange(96)[None,:]
truth=np.repeat(np.clip((60-xx)/20,0,1),48,axis=0).astype(np.float32)
photo=np.repeat((0.9-0.7*truth)[...,None],3,axis=-1)
raw=np.repeat((xx<50).astype(np.float32),48,axis=0)
raw[[0,-1]]=truth[[0,-1]]
core=np.repeat(xx<36,48,axis=0)
detailed=env['closed_form_alpha'](photo,raw,core,16)
assert np.abs(detailed[12:36,40:60]-truth[12:36,40:60]).mean()<0.015
assert np.all(detailed[core]==1)
print('PASS: detailed RGB alpha recovers known fractional transparency from a coarse mask and keeps the core exact')
photo=np.full((96,128,3),0.85,np.float32)
seed=np.zeros((96,128),np.float32);seed[15:65,20:90]=1
core=cv2.erode(seed.astype(np.uint8),np.ones((7,7),np.uint8)).astype(bool)
photo[seed>0]=[0.5,0.28,0.2]
photo[70:78,45:85]=[0.55,0.43,0.47]
alpha=env['closed_form_alpha'](photo,seed,core,4)
assert np.all(alpha[70:78,45:85]==0)
assert np.all(alpha[core]==1)
refined,locked=env['refine_matte'](photo,seed,3,0.98,'detailed',4,0.35)
assert np.isfinite(refined).all() and np.all(refined[locked]==1)
assert np.all(refined[74:78,45:85]==0)
assert env['refine_matte'].__defaults__[1]==4
print('PASS: conservative semantic trimap keeps the old floor-shadow region background and preserves the core')
