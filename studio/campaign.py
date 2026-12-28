"""Owner-approved ad copy, shot direction and a resolution-independent closing lockup."""
import json
import math
from pathlib import Path
import re
import unicodedata

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import treatments, style_learning

CATEGORIES=('product','technology','fashion','car','gym','performance','football','basketball','dance','rap','drill',*style_learning.DOMAINS,'other')
ROLES=('detail','action','signature','hero','wide','reaction','proof','reveal')
FIELDS={'brand':34,'product':54,'tagline':65,'cta':40}


def _regular(path):
    return not path.is_symlink() and not getattr(path,'is_junction',lambda:False)()


def collection(root, subject, video_ext):
    """Match the exact name by enumeration. Chat text is never used as a path."""
    root=Path(root)
    if not root.is_dir():
        return [],None
    key=subject.strip().casefold()
    rows=[p for p in root.iterdir() if _regular(p)]
    folders=[p for p in rows if p.name.casefold()==key and p.is_dir()]
    if len(folders)>1:
        raise ValueError('Two input folders have this name. Rename one and retry.')
    base=folders[0] if folders else None
    files=[p for p in (base.iterdir() if base else rows)
           if (base or p.stem.casefold()==key) and p.suffix.lower() in video_ext and _regular(p) and p.is_file()]
    files.sort(key=lambda p:p.name.casefold())
    if base and not files:
        raise ValueError('The matching input folder contains no usable videos. Add a video and retry.')
    if len(files)>80:
        raise ValueError('Keep up to 80 selected videos in one subject folder.')
    pack=read_brand(base/'brand.json') if base else None
    return files,pack


def read_brand(path):
    path=Path(path)
    if not _regular(path):
        raise ValueError('Use a regular brand.json file inside the subject folder.')
    if not path.exists():
        return None
    try:
        if not path.is_file() or path.stat().st_size>32768:
            raise ValueError()
        raw=json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError,ValueError) as err:
        raise ValueError('Could not read brand.json. Use UTF-8 JSON up to 32 KB.') from err
    return validate(raw)


def validate(raw):
    if not isinstance(raw,dict) or not raw.get('brand'):
        raise ValueError('Include a brand name in brand.json.')
    unknown=set(raw)-set(FIELDS)-{'category','accent','style','shots','length','framing'}
    if unknown:
        raise ValueError('Unsupported field in brand.json: '+str(sorted(unknown)[0])[:50])
    out={}
    for key,limit in FIELDS.items():
        text=raw.get(key,'')
        if (not isinstance(text,str) or len(text.strip())>limit or
            any(unicodedata.category(c) in ('Cc','Cs') for c in text)):
            raise ValueError(f'Use one line of up to {limit} characters for {key}.')
        if text.strip():out[key]=text.strip()
    if not out.get('brand'):
        raise ValueError('The brand name cannot be blank.')
    out['category']=raw.get('category','product')
    if out['category'] not in CATEGORIES:raise ValueError('Unknown campaign category.')
    accent=raw.get('accent','#D7BA83')
    if not isinstance(accent,str) or not re.fullmatch('#[0-9a-fA-F]{6}',accent):
        raise ValueError('Use a six-digit hex color for accent, e.g. #D7BA83.')
    out['accent']=accent
    if 'style' in raw:
        out['style']=treatments.resolve_archetype_name(raw['style'])
        if not out['style']:raise ValueError('Unknown campaign style.')
    if 'length' in raw:
        if type(raw['length'])!=int or not 5<=raw['length']<=180:raise ValueError('Use 5 to 180 seconds for campaign length.')
        out['length']=raw['length']
    roles=raw.get('shots',{})
    if not isinstance(roles,dict) or len(roles)>80 or any(
        not isinstance(k,str) or not k or len(k)>255 or re.search(r'[/\\:]',k) or v not in ROLES for k,v in roles.items()):
        raise ValueError('Use shot filenames and known roles in brand.json.')
    out['shots']={k.casefold():v for k,v in roles.items()}
    if len(out['shots'])!=len(roles):raise ValueError('Duplicate shot name in brand.json.')
    framing=raw.get('framing',{})
    if not isinstance(framing,dict) or len(framing)>80:
        raise ValueError('Use a filename map for protected framing.')
    if framing:
        out['framing']={}
        for name,span in framing.items():
            if (not isinstance(name,str) or not name or len(name)>255 or re.search(r'[/\\:]',name)
                or name.casefold() in out['framing'] or not isinstance(span,list) or len(span)!=2
                or any(type(v) not in (int,float) or not 0<=v<=1 for v in span) or span[0]>=span[1]):
                raise ValueError('For each filename give [left,right] between 0 and 1.')
            out['framing'][name.casefold()]=list(span)
    return out


def configure(options, pack):
    """Owner-approved style is a default. Explicit requests always win."""
    opts=dict(options)
    opts['_campaign']=validate(pack)
    if not any(opts.get(k) for k in ('style_archetype','intent','preset','style_profile','template')):
        desired=pack.get('style')
        if desired:
            preset=treatments.get_blueprint(desired)['legacy_preset']
            if preset not in (opts.get('excluded_presets') or ()):
                opts.update(style_archetype=desired,preset=preset)
    if not opts.get('length_set') and 'length' in pack:
        opts['length']=pack['length']
    opts.setdefault('mode','montage')
    return opts


def classify(path, pack):
    name=Path(path).name.casefold()
    if name in pack.get('shots',{}):return pack['shots'][name]
    words=set(re.findall('[a-z]+',Path(name).stem))
    for role,labels in (
        ('signature','signature logo mark badge label brand lettering'),
        ('hero','face hero packshot front beauty'),
        ('reveal','reveal finale finish closing final'),
        ('proof','test result proof demo after feature'),
        ('action','action moving movement use drive spin'),
        ('wide','wide environment lifestyle profile establishing'),
        ('detail','detail macro close texture craft dial material')):
        if words.intersection(labels.split()):return role
    return ''


def timeline(length,music,fps,variant,count,fast=False):
    """Match an authored rhythm to real downbeats, never shifting the soundtrack."""
    end=round(length*fps)
    hold=min(round(2.83*fps),int(end*.36))
    count=max(3,min(48,round(length/(.97 if fast else 1.64)),max(3,count)))
    count=min(count,max(3,int((length-hold/fps)/.49)+1))
    # Micro -> macro, immediate reveal, acceleration and a long afterbeat.
    profiles=((1.,1.24,.82,.65,.6,.81,1.3,1.4),
              (.79,1.46,1.35,.8,.58,.68,1.12,1.32),
              (1.35,1.15,.84,.72,.56,.52,.67,1.55),
              (.92,.72,1.26,.59,1.02,1.4,.74,1.22))
    weights=np.interp(np.linspace(0,7,count-1),np.arange(8),profiles[variant%4])
    target=np.cumsum(weights)*(end-hold)/weights.sum()
    events={}
    if music and not music.get('_unmetered_excerpt'):
        for at,level in zip(music.get('beats',()),music.get('strength',())):
            tick=round(float(at)*fps)
            if 0<tick<end:events[tick]=min(1.,max(.08,float(level)))
        drop=music.get('drop')
        if drop and 0<drop<length:events[round(drop*fps)]=1.25
    # Shortest path over beat candidates. Avoid cut collisions and protect the final read.
    states={0:(0.,())}
    base=max(1,int(.33*fps))
    for i,ideal in enumerate(target):
        final=i==len(target)-1
        radius=(.32 if final else .42)*fps
        ticks=sorted({round(ideal)}|{k for k in events if abs(k-ideal)<=radius})
        nxt={}
        for at in ticks:
            if at>end-hold+int(.16*fps):continue
            for prev,(cost,seq) in states.items():
                if at-prev<base:continue
                gap=(at-prev)-(ideal-(target[i-1] if i else 0))
                step=cost+((at-ideal)/radius)**2+.36*(gap/radius)**2
                if events:step-=.44*events.get(at,0)+.29*(at in events)
                if at not in nxt or step<nxt[at][0]:nxt[at]=(step,seq+(at,))
        states=nxt
    ticks=min(states.values())[1] if states else tuple(round(t) for t in target)
    return [0.]+[i/fps for i in ticks]+[length],[1.]+[events.get(i,.35) for i in ticks]+[.4]


def shot_priority(index,total,role,variant):
    """Prefer approved visual roles, leaving identity and chronology hard constraints intact."""
    if not role or total<3:return 0.
    sequence=(('hero','detail','action','signature','wide','detail','proof','hero','reveal'),
              ('detail','signature','wide','action','detail','proof','hero','detail','reveal'),
              ('action','detail','wide','proof','signature','action','detail','reveal','hero'),
              ('signature','detail','action','wide','proof','detail','hero','action','reveal'))[variant%4]
    target=sequence[round(index*8/(total-1))]
    if total==3 and index==1:
        target='signature' if variant%4!=3 else 'hero'
    if target==role:return 2.45
    if {target,role}<={'hero','reveal','wide'}:return .8
    if index==total-1:return -1.35
    if {target,role}<={'detail','proof','action'}:return .36
    return 0.


def _font(size,display=False):
    # System fonts only. Prefer widely distributed faces with Unicode coverage.
    for name in (('georgia.ttf','DejaVuSerif.ttf','times.ttf') if display else
                 ('segoeui.ttf','DejaVuSans.ttf','arial.ttf')):
        try:return ImageFont.truetype(name,size=max(8,int(size)))
        except OSError:pass
    return ImageFont.load_default(size=max(8,int(size)))


def _line(w,h,text,size,y,tracking,color,display,portrait,position="center"):
    """Draw a tracked line once, centered by actual ink bounds, then crop for cheap blending."""
    layer=Image.new('RGBA',(w,h),(0,0,0,0))
    draw=ImageDraw.Draw(layer)
    separated=text.isascii() and tracking>0
    units=list(text) if separated else [text]
    extent=.285 if position!="center" else (.76 if portrait else .79)
    for _ in range(6):
        font=_font(size,display)
        widths=[font.getlength(c) for c in units]
        gap=size*tracking if separated else 0.
        width=sum(widths)+(len(units)-1)*gap
        if width<=w*extent:break
        size*=w*extent*.97/width
    x=w*{"center":.5,"left":.195,"right":.805}[position]-width/2
    box=draw.textbbox((0,0),text,font=font)
    top=y*h-(box[1]+box[3])/2
    for glyph,advance in zip(units,widths):
        draw.text((x,top),glyph,font=font,fill=color)
        x+=advance+gap
    rect=layer.getbbox()
    if rect is None:raise ValueError('Brand text is empty after typesetting.')
    return rect,np.asarray(layer.crop(rect))[:,:,3].copy(),tuple(reversed(color))


def _smooth(x):
    x=max(0.,min(1.,x))
    return x*x*(3-2*x)


def empty_side(bgr):
    """Choose a quiet side only if there is detail on the opposite side of the actual output."""
    h,w=bgr.shape[:2]
    if w<1.38*h:
        return 'center'
    gray=cv2.cvtColor(cv2.resize(bgr,(144,80),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
    def score(patch):
        x=patch.astype(np.float32)
        edges=(np.abs(np.diff(x,axis=0)).mean()+np.abs(np.diff(x,axis=1)).mean())*.5
        return float(edges+.10*x.std()), float(np.percentile(x,95))
    left=score(gray[20:62,7:49])
    right=score(gray[20:62,95:137])
    for key,side,other in (('right',right,left),('left',left,right)):
        if side[0]<4.5 and side[1]<161 and other[0]>7. and side[0]<.36*other[0]:
            return key
    return 'center'


def protected_span(path,pack):
    """The owner can protect an off-centre mark, including on an unlabelled shot."""
    supplied=pack.get("framing",{}).get(Path(path).name.casefold())
    if supplied:
        return tuple(supplied)
    if classify(path,pack)=="signature" and pack.get("category") in ("product","technology","car","fashion"):
        return (.28,.72)
    return None


class ProtectedView:
    """Hold a horizontal region through a portrait conversion without distorting lettering.

    If the mark is wider than a full-height crop, blend the upper and lower
    edges into a dark matte. Never duplicate a line of type in a reflection.
    """
    def __init__(self,width,height,span):
        self.w,self.h=width,height
        self.span=span
        self.mask=None

    def compose(self,frame,index):
        h,w=frame.shape[:2]
        lo,hi=self.span
        wide=min(w,max(math.ceil(h*self.w/self.h),math.ceil(hi*w)-int(lo*w)))
        left=min(w-wide,max(0,round(((lo+hi)*w-wide)/2)))
        high=min(self.h,max(1,round(h*self.w/wide)))
        crop=cv2.resize(frame[:,left:left+wide],(self.w,high),
                        interpolation=cv2.INTER_AREA if wide>self.w else cv2.INTER_LINEAR)
        if high==self.h:
            return crop
        top=(self.h-high)//2
        if self.mask is None or self.mask[0]!=high:
            ramp=max(1,min(min(top,self.h-top-high),round(high*.13)))
            y=np.arange(self.h,dtype=np.float32)
            t=np.clip(np.minimum(y-top+1,top+high-y)/ramp,0.,1.)
            self.mask=(high,(t*t*(3.-2.*t))[:,None,None])
        canvas=cv2.copyMakeBorder(crop,top,self.h-top-high,0,0,cv2.BORDER_REPLICATE)
        return (np.array((18,11,7),np.float32)*(1.-self.mask[1])+canvas*self.mask[1]+.5).astype(np.uint8)


class Lockup:
    """Place approved type once, without chasing the product while the camera moves."""
    def __init__(self,pack,width,height,duration):
        self.w,self.h=width,height
        self.span=min(2.38,duration*.32)
        self.start=duration-self.span
        self.pack=pack
        self.position=None
        self.lower=height>1.3*width
        self.lines=[]
        self.votes=[]
        self.back=np.zeros((height,width,3),np.uint8)
        self.back[:]=(18,11,7)

    def layout(self,position):
        width,height=self.w,self.h
        pack=self.pack
        if self.lower:position="center"
        self.position=position
        beside=position!='center'
        base=min(width,height*1.58)
        portrait=height>width
        accent=tuple(bytes.fromhex(pack['accent'][1:]))
        # Keep dark brand colors readable on the navy background.
        if .2126*accent[0]+.7152*accent[1]+.0722*accent[2]<123:
            accent=tuple(round(255-.46*(255-x)) for x in accent)
        keys=[key for key in ('brand','product','tagline','cta') if pack.get(key)]
        positions=[.438,.55,.646,.719] if not portrait else [.424,.509,.585,.65]
        if len(keys)==1:
            positions[0]=.5
        elif len(keys)==2:
            positions=[.457,.571,.579,.585] if not portrait else [.46,.538,.542,.545]
        if beside:
            positions=[.413,.51,.603,.677] if len(keys)>=3 else [.454,.56,.56,.57]
            if len(keys)==1:positions[0]=.5
        if self.lower:
            positions=[.598,.664,.718,.766] if len(keys)>=3 else [.626,.692,.696,.7]
            if len(keys)==1:positions[0]=.662
        for idx,(key,scale,track,col) in enumerate((
            ('brand',.064,.19,(250,248,243)),('product',.018,.23,accent),
            ('tagline',.022,.038,(233,235,239)),('cta',.016,.13,accent))):
            if pack.get(key):
                size=base*scale*((1.5 if idx==0 else 1.77) if portrait else 1.)
                if beside:
                    size=width*(.049,.0195,.0225,.0195)[idx]
                self.lines.append((idx,*_line(width,height,pack[key],size,positions[idx],track,col,idx==0,
                                              portrait,position)))
        if self.lower:
            # Leave the top of the live product visible above the closing copy.
            ramp=np.clip((np.linspace(0,1,height,dtype=np.float32)-.322)/.29,0.,1.)
            self.scrim=(ramp*ramp*(3.-2.*ramp)*.94)[:,None,None]
        elif beside:
            # Protect the product. Blend a soft scrim on the text side only.
            ramp=np.clip((np.linspace(0,1,width,dtype=np.float32)-.57)/.19,0.,1.)
            if position=='left':ramp=ramp[::-1]
            self.scrim=(ramp*ramp*(3.-2.*ramp)*.58)[None,:,None]

    def apply(self,bgr,t):
        elapsed=t-self.start
        if elapsed<0:return bgr
        q=elapsed/self.span
        if not self.position:
            if len(self.votes)<6:self.votes.append(empty_side(bgr))
            if q<.066:return bgr
            placement=self.votes[0] if len(set(self.votes))==1 else 'center'
            if any(len(value)>limit for value,limit in ((self.pack.get('brand',''),11),
                   (self.pack.get('product',''),26),(self.pack.get('tagline',''),31),(self.pack.get('cta',''),25))):
                placement='center'
            self.layout(placement)
        fade=_smooth((q-.066)/.245)
        if self.position=='center' and not self.lower:
            weight=.91*fade
            frame=cv2.addWeighted(bgr,1.-weight,self.back,weight,0)
        else:
            alpha=self.scrim*fade
            frame=(bgr*(1.-alpha)+np.array([18,11,7],np.float32)*alpha+.5).astype(np.uint8)
        for i,(l,y,r,b),mask,col in self.lines:
            a=_smooth((q-.09-i*.043)/.175)
            if a<=0:continue
            shift=round(.018*self.h*(1.-a))
            sub=frame[y+shift:b+shift,l:r]
            alpha=(mask.astype(np.float32)*(a/255.))[...,None]
            sub[:]=np.clip(sub*(1.-alpha)+np.asarray(col,np.float32)*alpha+.5,0,255).astype(np.uint8)
        return frame
