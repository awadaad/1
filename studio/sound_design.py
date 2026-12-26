"""Small stereo sync effects and a bounded premaster. Final loudness is measured in FFmpeg."""
import math
import numpy as np
from scipy import signal

def _event(sr,kind,duration,pan,rng):
    t=np.arange(max(1,round(sr*duration)),dtype=np.float64)/sr
    f=t/duration
    hiss=rng.standard_normal(len(t))
    if kind=='air':
        x=signal.sosfilt(signal.butter(2,[300, min(sr*.45,4600)],btype='bandpass',fs=sr,output='sos'),hiss)
        x*=np.sin(np.pi*f)**2 * np.exp(-18*(f-.68)**2)
        p=pan*np.tanh(6*(f-.62))
    else:
        phase=2*np.pi*(47*t+3.4*(1-np.exp(-28*t)))
        x=(np.sin(phase)+.28*np.sin(2*phase))*np.exp(-9*t)+.18*hiss*np.exp(-78*t)
        p=pan*.16
    x*=np.clip(t/.003,0,1)*np.clip((duration-t)/.03,0,1)
    return (np.column_stack((x*np.sqrt(.5-.5*p),x*np.sqrt(.5+.5*p)))/
            max(.01,np.abs(x).max())).astype(np.float32)

def design_sfx_track(plan,total,*,sr=48000,style='',drop_t=None,breaks=(),speech_windows=(),
                     no_sfx=False,original=False,has_music=True,intensity=1.,seed=0):
    bus=np.zeros((round(total*sr),2),np.float32)
    if no_sfx or original or not len(bus): return bus
    rng=np.random.default_rng(seed)
    restrained=any(k in style.lower() for k in ('luxury','minimal','soft','cinematic','tribute'))
    gain=(.14 if has_music else .09)*min(1.2,max(0,intensity))*(.55 if restrained else 1.)
    def place(at,kind,duration,pan,level):
        pos=round(sr*(at-duration*.68 if kind=='air' else at))
        samples=_event(sr,kind,duration,pan,rng)
        a,b=max(pos,0),min(pos+len(samples),len(bus))
        if b>a:
            bus[a:b]+=samples[a-pos:b-pos]*gain*level
    last=-1.
    for i,shot in enumerate(plan):
        t=float(shot.get('t0',0.))
        if shot.get('dialogue') or shot.get('card') or t<.08:
            continue
        drop=drop_t is not None and abs(t-drop_t)<.015
        if not drop and (t-last<.64 or not (shot.get('sfx') or shot.get('fx_tags'))):
            continue
        pan=.65 if i%2 else -.65
        if drop or shot.get('sfx')=='whoosh' or shot.get('transition_in') in ('whip','zoom_through'):
            place(t,'air',.62 if drop else .28,pan,.58)
        if drop or shot.get('sfx')=='hit' or shot.get('impact_strength',0)>.55:
            place(t,'body',.49 if drop else .25,pan,1. if drop else .55)
        last=t
    for intervals,depth in ((breaks,0.),(speech_windows,.18)):
        for start,end,*_ in intervals:
            a,b=max(0,round(start*sr)),min(len(bus),round(end*sr))
            if b<=a: continue
            ramp=round(.03*sr)
            pre=min(ramp,a)
            post=min(ramp,len(bus)-b)
            bus[a-pre:a]*=np.linspace(1.,depth,pre)[:,None]
            bus[a:b]*=depth
            bus[b:b+post]*=np.linspace(depth,1.,post)[:,None]
    return bus

def master_audio(mix,*,sr=48000,target_lufs=-14.,true_peak_db=-1.,highpass_hz=30.,preserve_silence=True):
    """High-pass, estimate gated power, then limit intersample peaks. No time shift."""
    data=np.asarray(mix,dtype=np.float32)
    if not len(data) or not np.any(data):
        return data.copy()
    if data.ndim!=2 or data.shape[1]!=2 or not np.isfinite(data).all():
        raise ValueError('Expected finite stereo mix')
    silence=(data==0).all(axis=1) if preserve_silence else None
    sos=signal.butter(2,highpass_hz,fs=sr,btype='highpass',output='sos')
    # A one-way high-pass shifts low frequencies enough to distort timing
    # evidence on sparse tracks. Zero-phase filtering retains the source clock.
    out=(signal.sosfiltfilt(sos,data,axis=0,padlen=min(15,len(data)-1)).astype(np.float32)
         if len(data)>1 else data.copy())
    if silence is not None:
        out[silence]=0
    hop=round(sr*.1)
    power=np.sum(out**2,axis=1)
    levels=np.add.reduceat(power,np.arange(0,len(data),hop))/hop
    loud=levels[levels>1e-7]
    if not len(loud):
        return out
    gated=loud[loud>loud.mean()*.1]
    gain=min(4.,10**((target_lufs+.691)/20)/math.sqrt(float(gated.mean())))
    peak=0.
    # Bound RAM on long edits. Pad each analysis region for resampling.
    for i in range(0,len(out),sr*4):
        peak=max(peak,float(abs(signal.resample_poly(out[max(0,i-64):i+sr*4+64],4,1,axis=0)).max()))
    return out*min(gain,10**(true_peak_db/20)/max(1e-9,peak))
