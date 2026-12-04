"""Synthetic white-backdrop regression: protect skin, retain real shadow and metal."""
import pathlib,importlib.util
import torch
root=pathlib.Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('white_engine',root/'custom_nodes/studio_white/engine.py')
engine=importlib.util.module_from_spec(spec);spec.loader.exec_module(engine)
assert torch.cuda.is_available(),'CUDA required for the white-backdrop tests'
h,w=256,384
y,x=torch.meshgrid(torch.arange(h,device='cuda'),torch.arange(w,device='cuda'),indexing='ij')
cloth=.84+.02*torch.sin(x/9)+.015*y/h
contact=.16*torch.exp(-((x-190)/45)**2-((y-213)/12)**2)
src=(cloth-contact)[None,None].expand(1,3,h,w).clone()
mask=torch.zeros(1,1,h,w,device='cuda');mask[...,40:210,140:230]=1
src[...,40:210,140:230]=torch.tensor([.45,.24,.16],device='cuda')[None,:,None,None]
# A thin dark accessory omitted by segmentation must retain visible contrast.
src[...,90:130,239:241]=.48
# Uncovered coloured room corner must become a neutral extension, not a shadow.
src[...,:24,:24]=torch.tensor([.25,.08,.20],device='cuda')[None,:,None,None]
src[...,30:95,285:365]-=.14
out,protected,shadow,amount,field=engine.clean_white(src,mask)
assert torch.equal(out[protected.bool().expand_as(src)],src[protected.bool().expand_as(src)])
assert torch.isfinite(out).all() and torch.isfinite(shadow).all()
assert out[...,:20,40:110].std()<src[...,:20,40:110].std()*.3
assert out[...,212:225,170:210].mean()<out[...,212:225,30:70].mean()-.025
assert out[...,95:125,239:241].mean()<out[...,95:125,255:258].mean()-.12
assert out[...,:16,:16].mean()>.96
assert out[...,50:75,310:340].mean()<out[...,50:75,40:80].mean()-.04
assert (amount[protected.bool()]==0).all()
print('PASS: exact protected subject, reduced cloth variation, retained photographed contact shadow, preserved thin accessory contrast, neutral extension, finite CUDA fields')
no_wall,_,_,_,_=engine.clean_white(src,mask,wall_shadow_strength=0.)
assert no_wall[...,50:75,310:340].mean()>out[...,50:75,310:340].mean()+.04,'Broad background shadow control had no effect'
assert no_wall[...,212:225,170:210].mean()<no_wall[...,212:225,30:70].mean()-.025,'Disabling broad shadows also erased floor contact'
print('PASS: broad wall shadows can be whitened while local floor contact remains')
# A hand can touch the floor well above the person's lowest point. Its local
# shadow must survive independently of the global floor band around the feet.
contact_mask=torch.zeros_like(mask)
contact_mask[...,30:238,270:330]=1
contact_mask[...,150:166,80:220]=1
contact_shadow=.18*torch.exp(-((x-150)/42)**2-((y-168)/5)**2)
contact_source=(.96-contact_shadow)[None,None].expand(1,3,h,w).clone()
contact_source[...,30:238,270:330]=torch.tensor([.4,.22,.14],device='cuda')[None,:,None,None]
contact_source[...,150:166,80:220]=torch.tensor([.42,.24,.18],device='cuda')[None,:,None,None]
contact_out,_,_,_,_=engine.clean_white(contact_source,contact_mask)
contact_contrast=contact_out[...,166:174,130:170].mean()
control_level=contact_out[...,166:174,30:70].mean()
source_contrast=contact_source[...,166:174,130:170].mean()
source_control=contact_source[...,166:174,30:70].mean()
assert control_level-contact_contrast>.06,'Local hand contact shadow was erased'
assert control_level-contact_contrast>=(source_control-source_contrast)*.65,'Too little photographed hand shadow survived'
print('PASS: local hand contact shadow survives above the global floor band')
# Strong colour cast and a sampling gap must not turn a moderate real shadow
# into a black patch when normalized-convolution support is empty.
cast=src*torch.tensor([.90,.76,1.],device='cuda')[None,:,None,None]
cast[...,214:238,150:224]=torch.tensor([.55,.40,.60],device='cuda')[None,:,None,None]
out2,_,_,_,_=engine.clean_white(cast,mask)
assert out2[...,216:234,154:220].mean()>.40,'Missing samples manufactured a black floor patch'
print('PASS: sparse colour-cast shadow samples do not manufacture black patches')
try:engine.clean_white(src,torch.zeros_like(mask));raise AssertionError('Empty mask accepted')
except ValueError:pass
print('PASS: empty protection mask rejected')
identity,_=engine.develop_photo(src,mask,auto_white_balance=False)
assert torch.equal(identity,src)
lifted,_=engine.develop_photo(src,mask,exposure_ev=.8,auto_white_balance=False)
assert lifted[...,80:150,160:210].mean()>src[...,80:150,160:210].mean()
assert torch.isfinite(lifted).all() and lifted.min()>=0 and lifted.max()<=1
neutral,gains=engine.develop_photo(cast,mask,auto_white_balance=True)
before=cast[...,:20,40:100].mean((-2,-1)).std()
after=neutral[...,:20,40:100].mean((-2,-1)).std()
assert after<before*.5
print('PASS: disabled development is exact identity; exposure lifts midtones; backdrop white adaptation reduces colour cast')
# Automatic exposure is bounded and disabled by default in the engine API.
auto_dark,_=engine.develop_photo(src,mask,auto_white_balance=False,auto_exposure=True)
assert torch.isfinite(auto_dark).all() and auto_dark.mean()>identity.mean()
try:
 engine.develop_photo(src,torch.zeros_like(mask),auto_white_balance=False,auto_exposure=True)
except ValueError:
 pass
else:
 raise AssertionError('Automatic exposure must reject an empty subject mask')
print('PASS: automatic exposure lifts a dark subject and rejects empty masks')
# Skin-first metering must ignore bright clothing and must never darken a bright subject.
bright_cloth=src.clone()
bright_cloth[...,40:80,140:230]=torch.tensor([.97,.97,.97],device='cuda')[None,:,None,None]
auto_cloth,_=engine.develop_photo(bright_cloth,mask,auto_white_balance=False,auto_exposure=True)
assert auto_cloth[...,120:205,155:215].mean()>bright_cloth[...,120:205,155:215].mean()*1.15,'Bright clothing suppressed the skin exposure lift'
bright_subject=src.clone()
bright_subject[...,40:210,140:230]=torch.tensor([.82,.68,.58],device='cuda')[None,:,None,None]
auto_bright,_=engine.develop_photo(bright_subject,mask,auto_white_balance=False,auto_exposure=True)
assert auto_bright[...,40:210,140:230].mean()>=bright_subject[...,40:210,140:230].mean()-1e-4,'Automatic exposure darkened an already-bright subject'
print('PASS: skin metering ignores bright clothing and never darkens a bright subject')
