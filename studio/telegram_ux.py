"""Small Telegram interface. All callback data is untrusted until parsed."""
import re

CHOICES = {
    'format': ('auto', 'vertical', 'landscape'),
    'length': (10, 15, 20, 30, 45, 60),
    'pace': ('auto', 'slow', 'normal', 'fast', 'insane'),
    'platforms': ('all', 'youtube', 'tiktok', 'instagram'),
    'automusic': (True, False),
    'inspire': (True, False),
    'captions': (True, False),
    'quality': ('quick','director','masterpiece'),
}
LABELS = {'automusic':'Music','inspire':'Research','quality':'Render budget'}
def button(text, data):
    if not 0 < len(data.encode()) <= 64:
        raise ValueError('Telegram callback length')
    return {'text':text, 'callback_data':data}

def label(key, value):
    if type(value) is bool:
        return 'On' if value else 'Off'
    return f'{value}s' if key == 'length' else str(value).title()

def build_main_menu(cfg, queue_count=0, active_job=None):
    rows=[]
    for k,options in CHOICES.items():
        current=cfg.get(k, {'quality':'director','length':30,'format':'landscape'}.get(k,options[0]))
        if len(rows)==0 or len(rows[-1])==2:
            rows.append([])
        rows[-1].append(button(f'{LABELS.get(k,k.title())} · {label(k,current)}','ui:open:'+k))
    rows.extend([[button(f'Queue · {queue_count} waiting','ui:queue'),button('Progress','ui:status')],
                 [button('Diagnostics','ui:diagnostics')]])
    return ('EditorAI  /  '+('Editing' if active_job else 'Ready')+
            '\nSend a subject to start. Settings apply to new edits. An instruction in your message wins.',
            {'inline_keyboard':rows})

def parse_ux_callback(data):
    if not isinstance(data,str) or len(data)>64:
        return None
    if data in ('ui:home','ui:status','ui:diagnostics','ui:queue'):
        return ('nav' if data=='ui:home' else 'action',data[3:])
    match=re.fullmatch(r'ui:(open|set):([a-z]+)(?::([0-9]))?',data)
    if match:
        act,key,index=match.groups()
        if key in CHOICES:
            if act=='open' and index is None:
                return ('open',key)
            if act=='set' and index is not None and int(index)<len(CHOICES[key]):
                return ('setting',(key,CHOICES[key][int(index)]))
    if re.fullmatch('ui:cancel:[a-f0-9]{32}',data):
        return ('cancel',{'job_id':data.rsplit(':',1)[1]})
    match=re.fullmatch(r'ui:(fast|smooth|flip|why|[1-5]):([a-zA-Z0-9_-]{1,44})',data)
    if match:
        kind,oid=match.groups()
        if kind=='why':
            return ('why',dict(oid=oid))
        if kind.isdigit():
            return ('rate',dict(oid=oid,stars=int(kind)))
        changes={'fast':dict(pace='fast'),'smooth':dict(style='smooth'),'flip':dict(flip_format=True)}
        return ('remix',dict(oid=oid,overrides=changes[kind]))
    return None

def apply_menu_callback(cfg,data,queue_count=0,active_job=None):
    parsed=parse_ux_callback(data)
    if not parsed:
        return dict(kind='invalid',toast='Unknown control')
    kind,value=parsed
    if kind=='action':
        return dict(kind=kind,action=value)
    if kind=='open':
        rows=[[button(('✓ ' if cfg.get(value)==v else '')+label(value,v),f'ui:set:{value}:{i}')]
              for i,v in enumerate(CHOICES[value])]
        rows.append([button('Back','ui:home')])
        title=LABELS.get(value,value.title())
        if value=='quality':
            title+='\nQuick renders one edit. Director starts with two. Masterpiece compares up to four full edits and takes longer.'
        return dict(kind='nav',text=title,reply_markup={'inline_keyboard':rows})
    if kind in ('nav','setting'):
        delta={value[0]:value[1]} if kind=='setting' else {}
        text,markup=build_main_menu({**cfg,**delta},queue_count,active_job)
        return dict(kind=kind,cfg=delta,changed=bool(delta),text=text,reply_markup=markup)
    return dict(kind=kind,payload=value)

def _jobs(running,queued):
    for status,job in ([('Editing',running)] if running else [])+[('Waiting',j) for j in queued[:12]]:
        ident=job.get('_queue_id','')
        title=next((str(i['name']) for i in job.get('items') or [] if isinstance(i,dict) and i.get('name')),None)
        title=title or ('Source edit' if not job.get('text') else 'Custom brief')
        yield status,str(ident),' '.join(title.split())[:55]

def format_queue_panel(running=None,queued=()):
    rows=[f'{state} · {title}  /  {ident[:8]}' for state,ident,title in _jobs(running,queued)]
    if len(queued)>12:
        rows.append(f'{len(queued)-12} more waiting. Use /jobs for the full list.')
    return 'Edit queue\n'+('\n'.join(rows) or 'Nothing waiting.')

def build_queue_keyboard(running=None,queued=()):
    rows=[[button('Cancel '+title[:22]+' · '+ident[:8],'ui:cancel:'+ident)]
          for _,ident,title in _jobs(running,queued) if re.fullmatch('[a-f0-9]{32}',ident)]
    return dict(inline_keyboard=rows+[[button('Refresh','ui:queue'),button('Menu','ui:home')]])

def build_delivery_keyboard(oid,has_hq_link=False,hq_size_mb=None,include_remixes=True,include_ratings=True,rated_stars=None):
    rows=[]
    hq=[]
    if has_hq_link:
        hq.append(button('Download HQ','link:'+oid))
    if hq_size_mb is None or hq_size_mb<=49:
        hq.append(button('Send HQ','hq:'+oid))
    if hq:
        rows.append(hq)
    if include_remixes:
        rows.append([button(t,f'ui:{a}:{oid}') for a,t in [('fast','Faster'),('smooth','Smooth'),('flip','Flip aspect')]])
    if include_ratings and not rated_stars:
        rows.append([button(f'{n} ★',f'ui:{n}:{oid}') for n in range(1,6)])
    rows.append([button('Why this edit?', 'ui:why:'+oid),button('Another version','again:'+oid),button('Delete','del:'+oid)])
    return dict(inline_keyboard=rows)


def remix_settings(previous, action, rendered_format):
    """Persist only validated one-tap choices. Never edit the user's song or subject string."""
    result = {}
    if isinstance(previous, dict):
        for key, allowed in (("pace", ("fast",)), ("style", ("smooth",)), ("format", ("vertical","landscape"))):
            if previous.get(key) in allowed:
                result[key] = previous[key]
    if action.get("flip_format") is True:
        result["format"] = "landscape" if rendered_format=="vertical" else "vertical"
    if action.get("pace") == "fast":
        result["pace"] = "fast"
    if action.get("style") == "smooth":
        result["style"] = "smooth"
    return result


def apply_remix(options, requested):
    overrides=remix_settings(requested,{},None)
    for k in ("format", "pace"):
        if k in overrides:
            options[k]=overrides[k]
    if overrides.get("style") == "smooth":
        for key in ("style_profile","template","ref_style","dark_grade","aura_on","fx3d_on","flicker"):
            options.pop(key,None)
        options.update(intent="smooth",preset="cinematic",style_archetype="cinematic_emotional",
                       no_flash=True,no_glow=True,mode="montage",cinematic=True)
    return options


def explain_edit(result, sample_rate=48000):
    """A compact receipt generated from the winning render, without source paths or private prompts."""
    def readable(value):
        return " ".join(str(value).replace("_"," ").split())[:110]
    plan = result.get("creative_plan") or {}
    comp = result.get("competition") or {}
    metrics = comp.get("metrics") or {}
    sound = result.get("sound") or {}
    lines = ["Why this edit"]
    treatment=plan.get("treatment") or result.get("style_name")
    if treatment:
        parts = [readable(treatment).title()]
        if result.get("creative_category") and result["creative_category"]!="other":
            parts.append(readable(result["creative_category"]))
        if plan.get("approach"):
            parts.append(readable(plan["approach"])+" opening")
        lines.append(" · ".join(parts))
    signals = next((r.get("signals",{}) for r in plan.get("shortlist") or []
                    if isinstance(r,dict) and r.get("key")==treatment), {})
    labels = {"category":"subject category","song":"music","movement":"footage motion",
              "preset":"style choice","direction":"energy curve","rating":"your ratings",
              "reference":"reference edits","brief":"your brief","mood":"mood"}
    reasons=[label for k,label in labels.items() if isinstance(signals.get(k),(float,int)) and signals[k]>0]
    if reasons:
        lines.append("Matched "+", ".join(reasons[:5])+".")
    if plan.get("brand_hold_s"):
        lines.append(f"Brand close held for {plan['brand_hold_s']:.1f}s.")
    if sound:
        item=readable(sound.get("title") or "Selected recording")
        start=(result.get("excerpt") or {}).get("start_sample")
        if type(start) is int:
            item+=f" from {start/sample_rate:.3f}s"
        lines.append(item)
        details = []
        if sound.get("auditions"):
            details.append(f"{len(sound['auditions'])} auditions")
        if sound.get("windows_compared"):
            details.append(f"{sound['windows_compared']} windows")
        stats = sound.get("research") or {}
        for k,label in (('repeats','repeated sections'),('references','timing references'),('markers','hook markers'),
                        ('replay_peaks','replay peaks'),('lyric_cues','lyric cues')):
            if stats.get(k):
                details.append(f"{stats[k]} {label}")
        if details:
            lines.append(" · ".join(details))
        if sound.get("section_reason") or sound.get("why"):
            lines.append(readable(sound.get("section_reason") or sound["why"]))
        if (metrics.get("soundtrack") or {}).get("verified") is True:
            lines.append("Verified the selected audio against the export.")
        elif result.get("degraded"):
            lines.append("Audio verification incomplete. Review the export.")
    if comp.get("trials"):
        lines.append(f"{comp['trials']} completed render(s) · selected version {comp.get('winner',0)+1}")
    if metrics.get("lufs") is not None and metrics.get("true_peak") is not None:
        lines.append(f"{metrics['lufs']:.1f} LUFS · {metrics['true_peak']:.1f} dBTP")
    return "\n".join(lines)[:1500]
