"""Local studio-backdrop retouching. Never extracts or regenerates the subject."""
import torch
import torch.nn.functional as F


def smoothstep(x):
    x=x.clamp(0,1)
    return x*x*(3-2*x)


def white_surface(image,background):
    """Robust, smooth RGB illumination estimate from the photographed cloth."""
    h,w=image.shape[-2:]
    scale=min(1,512/max(h,w));shape=(max(8,round(h*scale)),max(8,round(w*scale)))
    rgb=F.interpolate(image,size=shape,mode='area')[0].permute(1,2,0)
    mask=F.interpolate(background.float(),size=shape,mode='area')[0,0]>.995
    yy,xx=torch.meshgrid(torch.linspace(-1,1,shape[0],device=image.device),torch.linspace(-1,1,shape[1],device=image.device),indexing='ij')
    features=torch.stack([torch.ones_like(xx),xx,yy,xx*xx,xx*yy,yy*yy,xx**3,xx*xx*yy,xx*yy*yy,yy**3],dim=-1)
    # White/grey paper samples only. Objects and strongly coloured room edges
    # cannot become evidence for the original white backdrop's exposure.
    valid=mask&(rgb.mean(-1)>.45)&((rgb.amax(-1)-rgb.amin(-1))<.20)
    if valid.sum()<64:raise ValueError('Not enough visible white backdrop. Supply a suitable studio photograph.')
    X=features[valid];Y=rgb[valid]
    weights=torch.ones_like(Y)
    coeff=None
    for _ in range(6):
        columns=[]
        for c in range(3):
            wt=weights[:,c].sqrt()
            columns.append(torch.linalg.lstsq(X*wt[:,None],Y[:,c]*wt).solution)
        coeff=torch.stack(columns,dim=-1)
        residual=Y-X@coeff
        # Upper-quantile fit resists dark folds and cast shadows.
        weights=torch.where(residual>=0,.75,.25)/(residual.abs()+.02)
    surface=(features@coeff).permute(2,0,1)[None].clamp(.3,1)
    return F.interpolate(surface,size=(h,w),mode='bilinear',align_corners=False)


@torch.inference_mode()
def clean_white(image,subject_mask,white_level=.985,wrinkle_cleanup=.95,shadow_strength=1.,edge_protection=0,wall_shadow_strength=1.):
    """Retouch source background and retain a separate source-shadow field.

    Input/output NCHW float32 on CUDA. Photographed interiors and the protected
    edge corridor are copied directly, not reconstructed from an alpha cutout.
    """
    import cupy as cp
    from cupyx.scipy.ndimage import distance_transform_edt,gaussian_filter
    if image.device.type!='cuda':raise RuntimeError('White backdrop cleanup requires CUDA.')
    if image.shape[0]!=1 or subject_mask.shape!=image[:,:1].shape:raise ValueError('Reference and mask must have matching dimensions.')
    # A low-threshold segmentation support includes several pixels of old cloth.
    # Use only certain foreground for hard protection, and keep the soft mask
    # for the adjustment strength at the photographed boundary.
    mask=(subject_mask>=.98)
    if not mask.any():raise ValueError('Subject mask is empty; refusing to retouch an unprotected photograph.')
    h,w=image.shape[-2:]
    foreground=mask[0,0].contiguous()
    with cp.cuda.Device(image.device.index or 0),cp.cuda.ExternalStream(torch.cuda.current_stream(image.device).cuda_stream):
        distance=distance_transform_edt(cp.from_dlpack(~foreground),float64_distances=False)
        d=torch.from_dlpack(distance)[None,None]
    surface=white_surface(image,~mask)
    luminance=(image*image.new_tensor([.2126,.7152,.0722])[None,:,None,None]).sum(1,keepdim=True)
    source_white=(surface*image.new_tensor([.2126,.7152,.0722])[None,:,None,None]).sum(1,keepdim=True)
    relative=(luminance/source_white.clamp_min(.1)).clamp(.15,1.1)
    # Normalized convolution never mixes body/skin into a background shadow.
    with cp.cuda.ExternalStream(torch.cuda.current_stream(image.device).cuda_stream):
        balanced=image/surface.clamp_min(.1)
        balanced_luma=balanced.mean(1,keepdim=True)
        paper=(balanced.amax(1,keepdim=True)-balanced.amin(1,keepdim=True)<.22*balanced_luma.clamp_min(.2))&(balanced_luma>.45)
        bg=cp.from_dlpack(((~mask)&paper)[0,0].float().contiguous())
        ratio=cp.from_dlpack(relative[0,0].contiguous())
        sig=max(1.,max(h,w)/1100)
        samples=gaussian_filter(bg,sig)
        filtered=gaussian_filter(ratio*bg,sig)/cp.maximum(samples,1e-5)
        # No samples means no estimate, not an opaque black shadow.
        fallback=cp.where(cp.from_dlpack(paper[0,0].contiguous())|(distance<48),ratio,1.)
        filtered=cp.where(samples>1e-3,filtered,fallback)
        shade=torch.from_dlpack(filtered)[None,None]
        shade=torch.where(d<12,relative,shade)
        rgb=cp.from_dlpack(image[0].permute(1,2,0).contiguous())
        support=gaussian_filter(bg,max(2.,max(h,w)/450))
        low=gaussian_filter(rgb*bg[...,None],(max(2.,max(h,w)/450),max(2.,max(h,w)/450),0))/cp.maximum(support,1e-5)[...,None]
        estimated=cp.from_dlpack(surface[0].permute(1,2,0).contiguous())
        low=cp.where((support>1e-3)[...,None],low,estimated)
        detail=image-torch.from_dlpack(low).permute(2,0,1)[None]
    ground=torch.where(foreground)[0].max()
    yy=torch.arange(h,device=image.device)[None,None,:,None]
    # Keep the broad floor zone at the bottom of the frame, but also detect
    # local contact points (for example, a hand planted well above the feet).
    floor=smoothstep((yy-(ground-.12*h))/(.04*h))
    rows=torch.arange(h,device=image.device,dtype=image.dtype)[None,None,:,None]
    bottom=torch.where(foreground[None,None],rows,-1).amax(dim=2,keepdim=True)
    valid=(bottom>=0).to(image.dtype)
    bottom=bottom.clamp_min(0)
    radius=max(2,round(w/256))
    kernel=(1,2*radius+1)
    support=F.avg_pool2d(valid,kernel,stride=1,padding=(0,radius))
    local_ground=F.avg_pool2d(bottom*valid,kernel,stride=1,padding=(0,radius))/support.clamp_min(1e-6)
    local_contact=smoothstep((yy-(local_ground-.015*h))/(.012*h))
    local_contact*=((support>.1)&(local_ground>max(.45*h,ground-.35*h))).to(image.dtype)
    floor=torch.maximum(floor,local_contact)
    proximity=1-smoothstep((d-.025*h)/(.16*h))
    # Distance is continuous; nearest-point identities are not. Using the latter
    # would create triangular Voronoi boundaries in the preserved floor shadow.
    shadow_zone=(floor*proximity).clamp(0,1)
    # Broad photographed wall shadows survive a small grey-scale opening;
    # narrow cloth creases are suppressed. Floor contacts use the finer field.
    darkness=(1-relative).clamp(0,.85)*(~mask).float()*paper.float()
    radius=max(16,round(max(h,w)/100))
    def maximum(a):return F.max_pool2d(F.max_pool2d(a,(1,2*radius+1),1,(0,radius)),(2*radius+1,1),1,(radius,0))
    broad=maximum(-maximum(-darkness))
    shadow=torch.maximum((1-shade).clamp(0,.85)*shadow_zone,broad*wall_shadow_strength)*shadow_strength
    neutral=image.new_full(image.shape,white_level)*(1-shadow)
    # Retain photographed fine contrast near the outline (e.g. thin jewellery
    # missed by segmentation) rather than replacing it with opaque white.
    detail_weight=(1-smoothstep((d-12)/100))*(1-shadow_zone)
    neutral=(neutral+detail.clamp(-.5,.03)*detail_weight).clamp(0,1)
    # Outside shadow regions, blend away source folds rather than synthesizing
    # a different environment. The low-frequency exposure is corrected first.
    corrected=(image/surface.clamp_min(.1)*white_level).clamp(0,1)
    retain_texture=(1-wrinkle_cleanup)*paper.float()
    backdrop=neutral*(1-retain_texture)+corrected*retain_texture
    # Smoothly meet the photographed edge. No opaque white paste near jewellery.
    amount=(1-subject_mask).clamp(0,1)
    if edge_protection>0:amount*=smoothstep((d-edge_protection)/max(4,edge_protection))
    protected=d<=edge_protection
    result=image*(1-amount)+backdrop*amount
    result=torch.where(protected.expand_as(image),image,result).clamp(0,1)
    return result,protected.float(),shadow,amount,surface


def _auto_exposure_ev(image,subject_mask):
    """Lift underexposed skin without reacting to bright clothing or backdrop.

    Metering the whole subject lets a white sweater or a bright rim light hide an
    underexposed face, and can even darken a correctly exposed portrait. Skin is
    the stable reference for a studio portrait: use the median luminance of skin
    pixels inside the subject. Fall back to filtered subject midtones when no
    skin is visible. Corrections only lift, so a bright subject is never darkened.
    """
    small=image[:,:,::4,::4]
    mask=subject_mask[:,:1,::4,::4]
    subject=mask[0,0]>=.5
    if subject.sum()<64:raise ValueError('Too few protected subject pixels for automatic exposure.')
    rgb=small[0].permute(1,2,0)
    a=rgb*255.
    r,g,b=a[...,0],a[...,1],a[...,2]
    y=(.299*r+.587*g+.114*b)/255.
    cb=128.-.168736*r-.331264*g+.5*b
    cr=128.+.5*r-.418688*g-.081312*b
    mx=a.amax(-1);mn=a.amin(-1)
    sat=torch.where(mx>0,(mx-mn)/mx.clamp_min(1),torch.zeros_like(mx))
    skin=subject&(cb>=77)&(cb<=127)&(cr>=133)&(cr<=173)&(y>.15)&(y<.95)&(sat>.15)
    if int(skin.sum())>=max(2048,int(subject.sum())*.01):
        q=torch.quantile(y[skin].float(),.5)
        target=.50
        cap=1.4
    else:
        values=y[subject]
        values=values[(values>.06)&(values<.95)]
        if values.numel()<64:raise ValueError('Too few usable subject pixels for automatic exposure.')
        q=torch.quantile(values.float(),.75)
        target=.48
        cap=1.0
    q=q.clamp(.02,.98)
    def linear(value):return torch.where(value<=.04045,value/12.92,((value+.055)/1.055).pow(2.4))
    ev=torch.log2(linear(q.new_tensor(target))/linear(q))
    # Only lift: an already-bright subject is not darkened automatically.
    return float(ev.clamp(0.,cap))


@torch.inference_mode()
def develop_photo(image,subject_mask,exposure_ev=0.,temperature=0.,tint=0.,auto_white_balance=True,auto_exposure=False):
    """Linear-light exposure and RGB white adaptation; no spatial skin processing."""
    if not auto_white_balance and not auto_exposure and exposure_ev==0 and temperature==0 and tint==0:
        return image,image.new_ones(3)
    if auto_exposure:
        exposure_ev=exposure_ev+_auto_exposure_ev(image,subject_mask)
    linear=torch.where(image<=.04045,image/12.92,((image+.055)/1.055).pow(2.4))
    gains=image.new_ones(3)
    if auto_white_balance:
        surface=white_surface(image,subject_mask<.02)
        sample=F.interpolate(surface,size=(64,64),mode='area')[0].reshape(3,-1).median(1).values
        sample=torch.where(sample<=.04045,sample/12.92,((sample+.055)/1.055).pow(2.4)).clamp_min(.03)
        gains=torch.exp(sample.log().mean()-sample.log()).clamp(.5,2.)
    manual=image.new_tensor([temperature*.005+tint*.00125,-tint*.0025,-temperature*.005+tint*.00125])
    gains=gains*torch.pow(2.,manual)
    gains=gains/(gains*image.new_tensor([.2126,.7152,.0722])).sum()
    developed=linear*gains[None,:,None,None]*(2.**exposure_ev)
    # A monotone highlight shoulder retains contrast rather than hard clipping
    # newly lifted skin/jewellery highlights. It cannot recover clipped input.
    if exposure_ev>0:
        developed=torch.where(developed<=.8,developed,1-.2*torch.exp(-(developed-.8)/.2))
    developed=developed.clamp(0,1)
    srgb=torch.where(developed<=.0031308,developed*12.92,1.055*developed.pow(1/2.4)-.055)
    return srgb.clamp(0,1),gains
