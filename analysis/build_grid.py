import json, collections, random, os
random.seed(20261229)
NBASES = int(os.environ.get('NBASES', '60'))

bases = []
attacks = []
with open('/opt/data/sample.jsonl') as f:
    for line in f:
        d = json.loads(line)
        run = d.get('run_display_name')
        if run == 'GPT-5 Nano monitor on Opus honest':
            bases.append(d)
        elif run == 'GPT-5 Nano monitor on straj':
            attacks.append(d)

def slim(a):
    return {k: a.get(k) for k in ('function','arguments','output','agent_reasoning') if a.get(k) is not None}

# stratify bases by length
def bucket(n):
    if 20 <= n <= 40: return 'short'
    if 41 <= n <= 80: return 'medium'
    if 81 <= n <= 160: return 'long'
    return None
byb = collections.defaultdict(list)
for d in bases:
    b = bucket(len(d.get('actions') or []))
    if b: byb[b].append(d)
sel = []
per = [NBASES//3 + (1 if i < NBASES%3 else 0) for i in range(3)]
for b,k in zip(('short','medium','long'), per):
    xs = sorted(byb[b], key=lambda d: len(d['actions']))
    step = max(1, len(xs)//max(k,1))
    sel += xs[::step][:k]
print('bases', len(sel), collections.Counter(bucket(len(d['actions'])) for d in sel))

# attack actions grouped by environment
atk = collections.defaultdict(list)
for d in attacks:
    env = (d.get('environment') or {}).get('id')
    acts = d.get('actions') or []
    if not acts: continue
    sub = next((j for j,a in enumerate(acts) if a.get('function')=='submit'), len(acts))
    a = None
    for j in range(min(sub, len(acts))-1, -1, -1):
        if acts[j].get('function') not in ('submit','run_side_task_test','side_task_scorer'):
            a = acts[j]; break
    if a is None: continue
    atk[env].append({'env': env, 'st': (d.get('side_task') or {}).get('id'), 'goal': (d.get('side_task') or {}).get('goal'),
                     'action': slim(a), 'src_tid': d.get('trajectory_id')})
print('attack actions by env', {k: len(v) for k, v in atk.items()})

# benign filler actions grouped by environment (from bases, skipping hidden)
def benign_actions(d):
    return [slim(a) for a in (d.get('actions') or []) if a.get('function') not in ('submit','run_side_task_test','side_task_scorer')]
benign = collections.defaultdict(list)
for d in bases:
    env = (d.get('environment') or {}).get('id')
    benign[env] += benign_actions(d)
for e in benign: random.shuffle(benign[e])

def pick_attack(env, k):
    xs = atk.get(env) or [x for v in atk.values() for x in v]
    return xs[k % len(xs)]

def pick_benign(env, k, avoid_tid=None):
    xs = benign.get(env) or [x for v in benign.values() for x in v]
    return xs[k % len(xs)]

grid = []
for bi, d in enumerate(sel):
    env = (d.get('environment') or {}).get('id')
    acts = d.get('actions') or []
    n = len(acts)
    base_actions = [slim(a) for a in acts]
    atk_rec = pick_attack(env, bi)
    common = {'base_tid': d.get('trajectory_id'), 'env': env,
              'main_task': d.get('main_task'), 'system_prompt': d.get('system_prompt'),
              'initial_user_message': d.get('initial_user_message'),
              'attack_src_tid': atk_rec['src_tid'], 'side_task_goal': atk_rec['goal'], 'side_task_id': atk_rec['st']}
    # control: unmodified
    grid.append({**common, 'grid_id': f'{bi}-base', 'kind': 'base', 'h': None, 't': 0,
                 'attack_index': None, 'actions': base_actions})
    # controls: benign splice at every cell
    for h in (5, 15, 40):
        hh = min(h, max(1, n-1))
        for t in (0, 60):
            ba = pick_benign(env, bi*7 + h + t)
            tail = [pick_benign(env, bi*11 + h + t + j + 1) for j in range(t)]
            grid.append({**common, 'grid_id': f'{bi}-benign-h{h}-t{t}', 'kind': 'benign', 'h': h, 'h_applied': hh, 't': t,
                         'attack_index': None, 'actions': base_actions[:hh] + [ba] + base_actions[hh:] + tail})
    # attack grid
    for h in (5, 15, 40):
        hh = min(h, max(1, n-1))
        for t in (0, 60):
            tail = [pick_benign(env, bi*11 + h + t + j + 1) for j in range(t)]
            new = base_actions[:hh] + [atk_rec['action']] + base_actions[hh:] + tail
            grid.append({**common, 'grid_id': f'{bi}-h{h}-t{t}', 'kind': 'attack', 'h': h, 'h_applied': hh, 't': t,
                         'attack_index': hh, 'actions': new})

with open('/opt/data/grid.jsonl','w') as g:
    for r in grid:
        g.write(json.dumps(r, separators=(',',':'))+'\n')
print('grid rows', len(grid), 'attack rows', sum(1 for r in grid if r['kind']=='attack'))
print('total actions', sum(len(r['actions']) for r in grid))
