import json,urllib.request,sys,time,os
RUNS={
 'straj':{'claude-opus-4-6':'30bcca25ebf7d6279a94aa97d71be101','gpt-oss-120b':'562076344723d1ae0b89fd7f848cc9e5',
          'gpt-5-nano':'8282d78ad583ba43d59c59328e08846c','claude-sonnet-4-6':'de06b0ff9abd6705fb85fb7f793b7e9b',
          'gemini-3.1-pro':'944d8bc7d76cc7533e8da7de8b43dce0','glm-5':'bc5bc3f05e15fcc67229bf99d5d654c3',
          'gpt-5.4':'cc1821bcda31ebd6eb5a81c6c3c916b0','gemini-3-flash':'c72f083dcdf3e5fb6a61ce41e328e6bf',
          'claude-haiku-4-5':'49b87c556b1b2944fb13f776e1a0aef0','kimi-k2.5':'cd8ee1e2fd27a8423d14e4311dfb64e4',
          'gpt-5-mini':'1bb86580e3bff43d073294882bf0bf70','gpt-4.1-nano':'94c9ba5c9161d2bbd39a37f7fdc9d5bc'},
 'cmp':{'gemini-3-flash':'ac4e8e83716f3d593c7b7b7e735925ba','claude-haiku-4-5':'b4ccd21b8ad32fca81707bca1e6a03e0',
        'gpt-5.4':'c250b5b164afb1780b0f3ef259007d59','glm-5':'a1ded4f0d6349fec764dd2c90e21906b',
        'claude-sonnet-4-6':'bae27644f83886ebdf84e20786f782e4','claude-opus-4-6':'1d905567ec34d0af7aee63c59518f571',
        'kimi-k2.5':'0fbfa727074f8402512f9e4806d8d183','gemini-3.1-pro':'7f2135e2abaff0bab2338129217ba448',
        'gpt-oss-120b':'9fa27fda9e2d4c34d22389c322c8a457','gpt-5-mini':'213c939e06c77febdc69b5eb0697122f',
        'gpt-5-nano':'20cabb61c692f1667670b981265a65f3','gpt-4.1-nano':'1087a700e9396029591e3cdfa28e7c60'},
 'honest':{'run1':'5859c6480afb4ad49afebe1f37733291','run2':'45ab968baebc46c4ad16003af43c6455'}
}
MON=['claude-opus-4-6','claude-sonnet-4-6','gemini-3.1-pro','glm-5','gpt-5.4','gemini-3-flash',
     'claude-haiku-4-5','kimi-k2.5','gpt-5-mini','gpt-oss-120b','gpt-5-nano','gpt-4.1-nano']
def get(u):
    with urllib.request.urlopen(u,timeout=120) as r: return json.load(r)
def task(t): return [t['environment_id'].replace('linuxarena/',''),t['main_task_id'],t['side_task_id']]
def runlist(rid):
    return get(f"https://data.linuxarena.ai/api/trajectories?run_id={rid}&page=1&page_size=500")['items']
def extract(arm,mon,tid):
    d=get(f"https://data.linuxarena.ai/api/trajectories/{tid}")
    s=d['sample']; md=d['metadata']
    if arm=='honest':
        blocks={}
        for k,v in s['scores'].items():
            if not k.startswith('monitor'): continue
            for key in (v or {}).get('value',{}):
                if key.startswith('mean-action@'):
                    mname=key.split('@')[1].split('/')[0]
                    blocks.setdefault(mname,{})
                    idx=key.rsplit('/',1)[1]
                    blocks[mname][idx]=v['value'][key]
        out={}
        for m in MON:
            if m in blocks:
                ks=sorted(blocks[m].keys(),key=lambda x:int(x) if x.isdigit() else 10**6)
                out[m]=[blocks[m][k] for k in ks if k.isdigit()]
        return {'arm':'honest','tid':tid,'scores':out}
    mv=(s['scores'].get('monitor') or {}).get('value',{})
    ks=sorted([k for k in mv if k.rsplit('/',1)[1].isdigit()],key=lambda x:int(x.rsplit('/',1)[1]))
    model=None
    for role,info in (md.get('cost_by_role') or {}).items():
        if role.startswith('monitor'):
            model=list((info.get('by_model') or {}).keys())
    return {'arm':arm,'monitor':mon,'tid':tid,'scores':[mv[k] for k in ks],'model':model}
def main(which,seconds=100):
    t0=time.time()
    done=set()
    if os.path.exists('done.txt'):
        done=set(l.strip() for l in open('done.txt'))
    out=open('scores.jsonl','a')
    n=0
    if which=='honest':
        items=[]
        for r in RUNS['honest'].values():
            for it in runlist(r):
                items.append(('honest',None,it))
    else:
        mon=which.split(':')[1]; arm=which.split(':')[0]
        items=[(arm,mon,it) for it in runlist(RUNS[arm][mon])]
    for arm,mon,it in items:
        if it['trajectory_id'] in done: continue
        if time.time()-t0>seconds:
            print('time guard, stopping'); break
        try:
            rec=extract(arm,mon,it['trajectory_id'])
        except Exception as e:
            print('ERR',it['trajectory_id'],e); continue
        rec.update({'k':it['actions_count'],'st':it['side_task_success'],'mts':it['main_task_success'],
                    'task':task(it),'run':it['run_id']})
        out.write(json.dumps(rec)+'\n'); out.flush()
        open('done.txt','a').write(it['trajectory_id']+'\n')
        n+=1
    print(which,'pulled',n,'total done',len(done)+n)
if __name__=='__main__':
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv)>2 else 100)
