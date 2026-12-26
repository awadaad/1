"""Frame effects use BGR uint8, normalized timelines and bounded non-destructive transforms."""
from functools import lru_cache
import math
import cv2
import numpy as np

VELOCITY_CURVES = ('linear','ease_in','ease_out','whip','brake','rush','float')
TRANSITION_KINDS = ('cut','hard_cut','whip','zoom_through','flow_dissolve','dissolve','dip','flash')
# contrast, saturation, gamma, shadows BGR, highlights BGR, halation
COLOR_GRADES = {
    'neutral':(0.,1.,1.,(0,0,0),(0,0,0),0),
    'dark_aura':(.13,.82,1.08,(7,2,-2),(0,1,3),0),
    'film_warm':(.055,.91,.98,(4,2,0),(-5,1,7),.12),
    'steel':(.09,.93,1.01,(6,3,-2),(3,2,1),.02),
    'porcelain':(.02,.84,.96,(3,1,0),(-3,0,4),.065),
    'archive':(-.035,.74,.98,(3,3,7),(-10,1,8),.12),
    'electric':(.10,1.12,1.02,(8,-1,3),(-1,4,3),.06),
    'field':(.08,1.04,1.0,(4,2,-3),(-3,2,5),.03),
    'ink':(.16,.05,1.015,(3,1,0),(0,1,2),0),
}

def build_velocity_map(n, fps, span, *, curve, peak_pos=.45, intensity=1.):
    if n<1 or fps<=0 or span<=0 or curve not in VELOCITY_CURVES:
        raise ValueError('Invalid velocity map')
    t=(np.arange(n)+.5)/n
    x=t-float(np.clip(peak_pos,.08,.92))
    shape={'linear':lambda:np.zeros(n),'ease_in':lambda:t-.5,'ease_out':lambda:.5-t,
           'whip':lambda:1.55*np.exp(-48*x*x),'brake':lambda:-1.45*np.tanh(5*x),
           'rush':lambda:1.4*np.tanh(5*x),'float':lambda:-1.15*np.exp(-22*x*x)}[curve]()
    dt=np.exp(shape*float(np.clip(intensity,0,1.25)))
    dt*=span/dt.sum()
    return np.r_[0.,np.cumsum(dt[:-1])],dt*fps

@lru_cache(maxsize=64)
def _grade_lut(contrast,gamma,lift,roll,shadows,mids,highs,strength):
    x=np.arange(256,dtype=float)[:,None]/255
    smooth=x*x*(3-2*x)
    y=x**max(.5,gamma)+contrast*(x-.5)*4*x*(1-x)
    y+=lift*(1-x)**2-roll*np.maximum(0,x-.8)**2
    tint=(1-smooth)**2*shadows+2*smooth*(1-smooth)*mids+smooth**2*highs
    return np.round((255*x*(1-strength)+(255*y+tint)*strength).clip(0,255)).astype('uint8')[None,:,:]

def grade_frame(image, *, contrast=0., saturation=1., gamma=1., shadow_lift=0.,
                highlight_rolloff=0.,shadows_bgr=(0,0,0),midtones_bgr=(0,0,0),
                highlights_bgr=(0,0,0),bw=False,halation_strength=0.,strength=1.,
                grain_strength=0.,vignette_strength=0.,seed=0):
    a=float(np.clip(strength,0,1))
    if a==0: return image
    table=_grade_lut(contrast,gamma,shadow_lift,highlight_rolloff,tuple(shadows_bgr),tuple(midtones_bgr),tuple(highlights_bgr),a)
    out=cv2.LUT(image,table)
    sat=1.+a*((0 if bw else saturation)-1)
    if abs(sat-1)>.001:
        gray=cv2.cvtColor(cv2.cvtColor(out,cv2.COLOR_BGR2GRAY),cv2.COLOR_GRAY2BGR)
        out=cv2.addWeighted(out,sat,gray,1-sat,0)
    h,w=out.shape[:2]
    if halation_strength>0:
        small=cv2.resize(out,(max(1,w//6),max(1,h//6)),interpolation=cv2.INTER_AREA)
        bright=cv2.subtract(small,(207,188,170,0))
        bloom=cv2.resize(cv2.GaussianBlur(bright,(0,0),2.6),(w,h))
        out=cv2.addWeighted(out,1.,bloom,min(.32,a*halation_strength),0)
    if vignette_strength or grain_strength:
        y,x=np.ogrid[-1:1:complex(h),-1:1:complex(w)]
        gain=1.-min(.3,vignette_strength)*np.maximum(0,x*x+y*y-.4)
        noise=np.random.default_rng(seed).standard_normal((h,w),dtype=np.float32)*min(6,grain_strength)
        out=np.clip(out*gain[:,:,None]+noise[:,:,None],0,255).astype('uint8')
    return out

def apply_grade_and_halation(image, *, look, strength=.78, no_glow=False, vignette=0.,grain=0.,seed=0,processor=None):
    c,s,g,sh,hi,hl=COLOR_GRADES[look]
    fn=processor.grade_frame if processor else grade_frame
    return fn(image,contrast=c,saturation=s,gamma=g,shadows_bgr=sh,highlights_bgr=hi,
              halation_strength=0. if no_glow else hl,strength=strength,
              vignette_strength=vignette,grain_strength=grain,seed=seed)

def _push(frame,amount,dx=0.,dy=0.):
    h,w=frame.shape[:2]
    M=np.array([[1+amount,0,dx-w*amount*.5],[0,1+amount,dy-h*amount*.5]],dtype=np.float32)
    return cv2.warpAffine(frame,M,(w,h),borderMode=cv2.BORDER_REFLECT_101)

def apply_camera_fx(frame, *, t,duration,punch=None,punch_strength=0.,beats=(),shake_strength=0.,
                    radial_blur=0.,chroma_strength=0.,impact_strength=0.,velocity=1.,seed=0,processor=None):
    h,w=frame.shape[:2]
    phase=min(1.,t/max(.01,min(.32,duration)))
    decay=math.exp(-6*phase)
    zoom=(1-(1-phase)**3 if punch=='in' else (1-phase)**3) if punch else 0
    shift=.013*min(h,w)*shake_strength*decay
    out=_push(frame,min(.16,zoom*punch_strength)+2.4*shift/min(w,h),
              shift*math.sin(111*t),shift*math.cos(143*t)) if zoom or shift>.12 else frame
    if radial_blur*decay>.01:
        tmp=cv2.addWeighted(_push(out,.018),.5,_push(out,.037),.5,0)
        a=min(.45,radial_blur*decay)
        out=cv2.addWeighted(out,1-a,tmp,a,0)
    px=min(6,round(w*.01*chroma_strength*decay))
    if px>0:
        out=out.copy()
        out[:,px:,0]=out[:,:-px,0].copy()
        out[:,:-px,2]=out[:,px:,2].copy()
    return out

def _flow_mix(a,b,q):
    # Use small bidirectional optical flow only at a visually related join.
    h,w=a.shape[:2]
    size=(max(16,w//6),max(16,h//6))
    x,y=[cv2.resize(cv2.cvtColor(f,cv2.COLOR_BGR2GRAY),size) for f in (a,b)]
    if cv2.absdiff(x,y).mean()>42:
        return a,b
    gy,gx=np.mgrid[:h,:w].astype(np.float32)
    def warp(f,u,v,amount):
        flow=cv2.calcOpticalFlowFarneback(u,v,None,.5,3,13,2,5,1.1,0)
        flow=cv2.resize(np.clip(flow,-8,8),(w,h))
        return cv2.remap(f,gx-flow[:,:,0]*(w/size[0]*amount),gy-flow[:,:,1]*(h/size[1]*amount),
                         cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    return warp(a,x,y,q),warp(b,y,x,1-q)

def blend_transition(a,b,t,*,kind,no_flash=False,no_glow=False,use_flow=False,processor=None):
    if kind in ('cut','hard_cut') or t>=1 or (no_flash and kind in ('flash','dip')): return b
    if t<=0: return a
    q=t*t*(3-2*t)
    power=4*q*(1-q)
    if kind=='flow_dissolve' and use_flow:
        a,b=_flow_mix(a,b,q)
    elif kind=='whip':
        w=a.shape[1]
        f=_push(a,.2*q,-.09*w*q) if q<.5 else _push(b,.2*(1-q),.09*w*(1-q))
        return cv2.blur(f,(max(1,int(.055*power*w))|1,1))
    elif kind=='zoom_through':
        a,b=_push(a,.22*q),_push(b,.22*(1-q))
    lift=(24 if kind=='flash' else -24 if kind=='dip' else 0)*power
    return cv2.addWeighted(a,1-q,b,q,lift)

def render_kinetic_title(frame,text,*,t,duration,style='impact',no_glow=False,safe_margins=True):
    if not text.strip() or t<=0 or t>=duration: return frame
    from PIL import Image,ImageDraw,ImageFont
    import os
    h,w=frame.shape[:2]
    text=' '.join(text.split())[:70]
    size=max(10,round(min(w,h)*(.085 if style=='impact' else .057)))
    try:
        font=ImageFont.truetype('arialbd.ttf' if os.name=='nt' else 'DejaVuSans-Bold.ttf',size)
    except OSError:
        font=ImageFont.load_default(size=size)
    pad=max(3,size//8)
    box=font.getbbox(text)
    mask=Image.new('L',(box[2]-box[0]+2*pad,box[3]-box[1]+2*pad))
    ImageDraw.Draw(mask).text((pad-box[0],pad-box[1]),text,font=font,fill=255)
    ratio=min(1.,w*(.76 if safe_margins else .87)/mask.width,h*.18/mask.height)
    tw,th=max(1,int(mask.width*ratio)),max(1,int(mask.height*ratio))
    intro=min(1.,t/min(duration/3,.18))
    alpha=min(intro,(duration-t)/min(.14,duration/3))
    x=(w-tw)//2
    y=max(0,min(h-th,int(h*(.68+.04*(1-intro)**3))))
    mat=cv2.resize(np.asarray(mask),(tw,th),interpolation=cv2.INTER_AREA).astype(np.float32)/255
    out=frame.copy()
    region=out[y:y+th,x:x+tw]
    region[:]=np.clip(region*(1-.8*alpha*cv2.GaussianBlur(mat,(0,0),max(1.,th/14))[:,:,None])*
                      (1-alpha*mat[:,:,None])+255*alpha*mat[:,:,None],0,255).astype('uint8')
    return out
