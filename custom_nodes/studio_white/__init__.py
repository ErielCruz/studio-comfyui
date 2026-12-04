"""White studio backdrop retouching, orchestrated by native ComfyUI."""
import torch
import torch.nn.functional as F
import comfy.model_management as mm
from .engine import clean_white,develop_photo


class StudioWhiteBackdrop:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'reference':('IMAGE',),'subject_mask':('MASK',),
            'mode':(['fast','quality'],{'default':'quality'}),
            'white_level':('FLOAT',{'default':.985,'min':.90,'max':1.,'step':.005}),
            'wrinkle_cleanup':('FLOAT',{'default':.95,'min':0.,'max':1.,'step':.05}),
            'shadow_strength':('FLOAT',{'default':1.,'min':0.,'max':1.5,'step':.05})},
            'optional':{'keep_original':('MASK',),'extend_white':('MASK',),
                'wall_shadow_strength':('FLOAT',{'default':1.,'min':0.,'max':1.,'step':.05})}}
    RETURN_TYPES=('IMAGE','MASK','MASK','MASK')
    RETURN_NAMES=('cleaned','protected_original','source_shadow','adjustment_mask')
    FUNCTION='run'
    CATEGORY='Studio / White Backdrop'
    DESCRIPTION='Clean the photographed white backdrop. Preserve definite subject pixels, original fine contrast and photographed contact shadows. No subject generation or cutout paste.'
    def run(self,reference,subject_mask,mode,white_level,wrinkle_cleanup,shadow_strength,keep_original=None,extend_white=None,wall_shadow_strength=1.):
        device=mm.get_torch_device()
        if device.type!='cuda':raise RuntimeError('CUDA is required for this workflow.')
        mm.free_memory(2*1024**3,device)
        outs=[];protected=[];shadows=[];amounts=[]
        for i,photo in enumerate(reference):
            mm.throw_exception_if_processing_interrupted()
            src=photo[...,:3].permute(2,0,1)[None].to(device,dtype=torch.float32)
            def get_mask(m):
                if m is None:return None
                if m.ndim==2:m=m[None]
                a=m[min(i,len(m)-1)][None,None].to(device,dtype=torch.float32)
                if a.shape[-2:]!=src.shape[-2:]:raise ValueError('Masks must match the reference canvas.')
                return a
            mask=get_mask(subject_mask)
            h,w=src.shape[-2:];scale=min(1,2048/max(h,w)) if mode=='fast' else 1
            if scale<1:
                size=(max(8,round(h*scale)),max(8,round(w*scale)))
                small=F.interpolate(src,size=size,mode='area');sm=F.interpolate(mask,size=size,mode='bilinear',align_corners=False)
                result,_,shadow,amount,_=clean_white(small,sm,white_level,wrinkle_cleanup,shadow_strength,wall_shadow_strength=wall_shadow_strength)
                # Upscale only the adjustment field. Never resample the original subject.
                result=src+F.interpolate(result-small,size=(h,w),mode='bilinear',align_corners=False)
                shadow=F.interpolate(shadow,size=(h,w),mode='bilinear',align_corners=False)
                amount=F.interpolate(amount,size=(h,w),mode='bilinear',align_corners=False)
            else:result,_,shadow,amount,_=clean_white(src,mask,white_level,wrinkle_cleanup,shadow_strength,wall_shadow_strength=wall_shadow_strength)
            core=mask>=.98
            keep=get_mask(keep_original)
            if keep is not None:core|=keep>.5
            extension=get_mask(extend_white)
            if extension is not None:
                edit=extension.clamp(0,1)*(1-mask).clamp(0,1)
                result=result*(1-edit)+white_level*edit
                amount=torch.maximum(amount,edit)
            result=torch.where(core.expand_as(src),src,result).clamp(0,1)
            amount=torch.where(core,0,amount)
            outs.append(result[0].permute(1,2,0).cpu());protected.append(core[0,0].float().cpu())
            shadows.append(shadow[0,0].cpu());amounts.append(amount[0,0].cpu())
        return torch.stack(outs),torch.stack(protected),torch.stack(shadows),torch.stack(amounts)


class StudioPhotoDevelop:
    @classmethod
    def INPUT_TYPES(cls):return {'required':{'reference':('IMAGE',),'subject_mask':('MASK',),
        'exposure_ev':('FLOAT',{'default':0.,'min':-2.,'max':2.,'step':.05}),
        'temperature':('FLOAT',{'default':0.,'min':-100.,'max':100.,'step':1.}),
        'tint':('FLOAT',{'default':0.,'min':-100.,'max':100.,'step':1.}),
        'auto_white_balance':('BOOLEAN',{'default':True}),
        'auto_exposure':('BOOLEAN',{'default':True})}}
    RETURN_TYPES=('IMAGE',)
    FUNCTION='run'
    CATEGORY='Studio / White Backdrop'
    DESCRIPTION='Photographic linear-light exposure and white balance. Changes source colours without generating or smoothing detail. Background paper provides the optional neutral-white reference.'
    def run(self,reference,subject_mask,exposure_ev,temperature,tint,auto_white_balance,auto_exposure):
        device=mm.get_torch_device();mm.free_memory(2*1024**3,device);out=[]
        for i,im in enumerate(reference):
            rgb=im[...,:3].permute(2,0,1)[None].to(device,dtype=torch.float32)
            mask=subject_mask[min(i,len(subject_mask)-1)][None,None].to(device,dtype=torch.float32)
            if mask.shape[-2:]!=rgb.shape[-2:]:raise ValueError('Subject mask must match the reference.')
            result,_=develop_photo(rgb,mask,exposure_ev,temperature,tint,auto_white_balance,auto_exposure)
            out.append(result[0].permute(1,2,0).cpu())
        return (torch.stack(out),)


class StudioCoverageFill:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'coverage': ('MASK',), 'subject_mask': ('MASK',),
                'margin': ('INT', {'default': 24, 'min': 0, 'max': 128}),
                'edge_inset': ('INT', {'default': 12, 'min': 0, 'max': 64})},
                'optional': {'force_fill': ('MASK',), 'protect': ('MASK',)}}
    RETURN_TYPES = ('MASK',)
    FUNCTION = 'run'
    CATEGORY = 'Studio / White Backdrop'
    def run(self, coverage, subject_mask, margin, edge_inset, force_fill=None, protect=None):
        # Work on the reference canvas. Protect a margin around the subject;
        # inset the coverage to clean a narrow band along the fabric edge.
        c = coverage[:, None].float()
        s = subject_mask[:, None].float()
        if c.shape[-2:] != s.shape[-2:]:
            c = F.interpolate(c, size=s.shape[-2:], mode='bilinear', align_corners=False)
        c = (c > .3).float()
        s = (s > .02).float()
        if not bool(c.flatten(1).any(dim=1).all()):
            raise ValueError('Backdrop detection is empty; review the photo or provide a coverage mask.')
        if not bool(s.flatten(1).any(dim=1).all()):
            raise ValueError('Subject mask is empty; refusing to propose fill.')
        k = 2 * margin + 1
        if margin:
            s = F.max_pool2d(F.max_pool2d(s, (1,k), 1, (0,margin)), (k,1), 1, (margin,0))
        if edge_inset:
            k = 2 * edge_inset + 1
            inv = 1 - c
            inv = F.max_pool2d(F.max_pool2d(inv, (1,k), 1, (0,edge_inset)), (k,1), 1, (edge_inset,0))
            c = 1 - inv
        fill = 1-c
        for mask, force in ((force_fill, True), (protect, False)):
            if mask is None:
                continue
            if mask.ndim == 2:
                mask = mask[None]
            edit = mask[:, None].float()
            if edit.shape[-2:] != s.shape[-2:]:
                raise ValueError('Editable masks must match the reference canvas.')
            edit = edit.clamp(0, 1)
            fill = torch.maximum(fill, edit) if force else fill * (1-edit)
        return ((fill*(1-s))[:,0],)


NODE_CLASS_MAPPINGS={'StudioWhiteBackdrop':StudioWhiteBackdrop,'StudioPhotoDevelop':StudioPhotoDevelop,'StudioCoverageFill':StudioCoverageFill}
NODE_DISPLAY_NAME_MAPPINGS={'StudioWhiteBackdrop':'Clean Original White Backdrop — Keep Real Shadows','StudioPhotoDevelop':'Exposure and White Balance — Photographic','StudioCoverageFill':'Propose Uncovered Area (Experimental)'}
