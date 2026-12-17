# SPDX-License-Identifier: Apache-2.0
from travelcost import *
import severity as severity
import moving_tracks as tracks
import window_score
import common as cm
from copy import deepcopy
def require(ok):
    if not ok:raise ValueError('schema')
def number(x):
    return type(x) in (float,int) and math.isfinite(x)
def schema(spec,a,s):
    key=spec['key']
    require(type(a)==dict and set(a)=={key} and type(a[key])==list)
    prompt=spec.get('prompt','')
    def pose(p,timed=False):
        require(set(p)==({'x','y','theta_deg','t'} if timed else {'x','y','theta_deg'}))
        require(all(number(x) for x in p.values()))
        if '[-10,30]' in prompt: require(-10<=p['x']<=30 and -10<=p['y']<=30)
        if '720' in prompt and '[-720,720]' in prompt:require(abs(p['theta_deg'])<=720)
    def path(ps,timed):
        require(type(ps)==list and 2<=len(ps)<=64)
        for p in ps:pose(p,timed)
    if key=='poses':path(a[key],s['kind']!='static')
    elif key=='frames':
        require(2<=len(a[key])<=64)
        for f in a[key]:
            require(set(f)=={'poses','t'} and number(f['t']) and set(f['poses'])=={b['id'] for b in s['bodies']})
            for p in f['poses'].values():pose(p)
    else:
        require(1<=len(a[key])<=32)
        for move in a[key]:
            require(set(move)=={'object','poses'} and move['object'] in s['starts'])
            path(move['poses'],s['kind']=='time_multi')
    return a
def ends(spec,s,a):
    if spec.get('hard'):
        from v03_1000_v1.replay_intake import endpoint
        if not endpoint(s,a)['complete']:return False
        if 'poses' in a and 'Start exactly' in spec.get('prompt',''):
            q=a['poses'][0]
            return dist(q,s['start'])<=1e-7 and angle(q,s['start'])<=1e-7
        if 'moves' in a or 'actions' in a:
            cur=s['starts'].copy()
            for m in a.get('moves',a.get('actions')):
                p,q=cur[m['object']],m['poses'][0]
                dt,at=(1e-6,1e-6) if 'moves' in a else (.100001,2.000001)
                if dist(p,q)>dt or angle(p,q)>at:return False
                cur[m['object']]=m['poses'][-1]
        return True
    if 'frames' in a:
        pairs=[(b,a['frames'][0]['poses'][b['id']],a['frames'][-1]['poses'][b['id']]) for b in s['bodies']]
    else:pairs=[(s,a['poses'][0],a['poses'][-1])]
    return all(dist(p,b['start'])<=1e-7 and angle(p,b['start'])<=1e-7 and dist(q,b['goal'])<=.100000001 and angle(q,b['goal'])<=2.000000001 for b,p,q in pairs)

def compute(spec,answer):
 s=spec['scene']
 if 'key' not in spec:spec=dict(spec,key='poses' if s['kind']=='static' else 'frames')
 a=schema(spec,answer,s)
 if any(abs(q['theta_deg'])>1440 or abs(q['x'])>250 or abs(q['y'])>250 for x,y,_,_ in tracks.Task(spec).edges(a) for side in [x,y] for q in side.values()):
  raise ValueError("pose out of range")
 if not ends(spec,s,a):return dict(status='endpoint_failure')
 if spec.get('hard'):
  from v03_1000_v1.replay_intake import verify
  raw=verify(s,deepcopy(a),.01)
  ok=raw['accepted']
  status='valid' if ok else raw.get('status',raw.get('reason','violated'))
  why=raw.get('reason',status)
 else:
  scene=deepcopy(s)
  if scene['kind']=='static':scene['goal']=deepcopy(a['poses'][-1])
  else:
   for b in scene['bodies']:b['goal']=deepcopy(a['frames'][-1]['poses'][b['id']])
  raw=cm.route_check(scene,a,.01)
  status=raw['status'];why=raw.get('reason',status);ok=status=='valid'
 if ok:
  cost=length(s,a)
  return dict(status='valid',SSR=100.,SFS=100.,ME=100.*min(1.,spec['reference_cost']/cost) if cost else 100.,cost=cost)
 if status in ('unknown','continuous_unresolved','format_error','format_or_contract_error'):return dict(status=status,reason=why)
 t=tracks.Task(spec)
 fail=severity.physical(t,a)
 if fail:return dict(status='violated',reason=fail)
 z=severity.Scene(spec)
 r=z.route(a,tol=severity.TOL)
 if len(t.bodies)==1 and r['lo']<.2:r=z.route(a,tol=.000025 if r['lo']>.0001 else .000005)
 r['strict']=0
 v=window_score.v1pts(r)
 prof=window_score.calc(window_score.Eval(spec) if v>0 else None,a,r,16)
 return dict(status='violated',reason=why,SFS=prof['win'])
