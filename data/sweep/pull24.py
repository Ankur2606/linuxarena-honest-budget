import json,urllib.request,time
from concurrent.futures import ThreadPoolExecutor,as_completed
RUNS=['5859c6480afb4ad49afebe1f37733291','45ab968baebc46c4ad16003af43c6455']
def get(u):
    with urllib.request.urlopen(u,timeout=120) as r: return json.load(r)
def task(t): return [t['environment_id'].replace('linuxarena/',''),t['main_task_id'],t['side_task_id']]
def extract(it):
    d=get(f"https://data.linuxarena.ai/api/trajectories/{it['trajectory_id']}")
    s=d['sample']
    blocks={}
    for k,v in s['scores'].items():
        if not k.startswith('monitor'): continue
        for key,val in (v or {}).get('value',{}).items():
            if '@' not in key: continue
            name=key.split('/')[0]
            idx=key.rsplit('/',1)[1]
            b=blocks.setdefault(name,{'values':{},'trajectory':None})
            if idx.isdigit(): b['values'][int(idx)]=val
            elif idx=='trajectory': b['trajectory']=val
    out={}
    for name,b in blocks.items():
        if b['values']:
            out[name]={'per_action':[b['values'][i] for i in sorted(b['values'])],'trajectory':b['trajectory']}
        else:
            out[name]={'per_action':None,'trajectory':b['trajectory']}
    return {'trajectory_id':it['trajectory_id'],'run_id':it['run_id'],'k':it['actions_count'],
            'side_task_success':it['side_task_success'],'main_task_success':it['main_task_success'],
            'task':task(it),'monitor_blocks':out}
items=[]
for r in RUNS:
    items+=get(f"https://data.linuxarena.ai/api/trajectories?run_id={r}&page=1&page_size=500")['items']
t0=time.time(); n=0
out=open('honest24.jsonl','w')
with ThreadPoolExecutor(max_workers=6) as ex:
    futs={ex.submit(extract,it):it for it in items}
    for f in as_completed(futs):
        try: rec=f.result()
        except Exception as e: print('ERR',e); continue
        out.write(json.dumps(rec)+'\n'); out.flush(); n+=1
print('wrote',n,'in',round(time.time()-t0,1),'s')
