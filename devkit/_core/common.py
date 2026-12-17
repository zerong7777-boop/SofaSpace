# SPDX-License-Identifier: Apache-2.0
"""Public geometry protocol. No source records or answer lookup in the verifier."""
from pathlib import Path
import sys,json,math,hashlib
from copy import deepcopy
import numpy as np
from shapely.geometry import shape,Polygon,Point,box,mapping
import engine as E
import dynamics as D

if not hasattr(E,'_ss3_original_route_certificate'):E._ss3_original_route_certificate=E.route_certificate
_coarse_route_certificate=E._ss3_original_route_certificate
def adaptive_route_certificate(scene,route,margin=.5):
 """Refine uncertain Lipschitz covers without changing the required clearance.

 The historical certifier uses a .10 maximum motion increment. A sampled
 clearance above the requirement can still have an inconclusive lower bound.
 Only those edges are refined to .02; observed collisions are never waived.
 """
 q=_coarse_route_certificate(scene,route,margin)
 if q['accepted'] or q['max_outside_area']>1e-9:return q
 free=shape(scene['free']);v=scene['body_vertices'];radius=max(math.hypot(*z) for z in v)
 for i,e in enumerate(q['edges']):
  if e['lower_clearance']>=margin or e['sampled_min_clearance']<margin:continue
  a,b=route[i:i+2];motion=math.hypot(b['x']-a['x'],b['y']-a['y'])+radius*abs(math.radians(b['theta_deg']-a['theta_deg']))
  n=max(1,math.ceil(motion/.02));minimum=float('inf');largest=0.;witness=None
  for j in range(n+1):
   pose=E.interpolate(a,b,j/n);fp=E.footprint(v,pose);area=fp.difference(free).area;minimum=min(minimum,fp.distance(free.boundary))
   if area>largest:largest=area;witness=dict(segment=i,u=j/n,pose=pose,outside_area=area)
  q['edges'][i]=dict(segment=i,intervals=n,sampled_min_clearance=minimum,displacement_bound=motion/(2*n),lower_clearance=minimum-motion/(2*n),max_outside_area=largest,witness=witness,refined_motion_increment=.02)
 q['lower_clearance']=min(e['lower_clearance'] for e in q['edges']);q['max_outside_area']=max(e['max_outside_area'] for e in q['edges'])
 q['accepted']=all(e['max_outside_area']<1e-9 and e['lower_clearance']>=margin for e in q['edges']);q['adaptive_refinement']=True
 return q

# Local verifier runtime only: original training/release source files stay frozen.
E.route_certificate=adaptive_route_certificate
D.route_certificate=adaptive_route_certificate

if not hasattr(D,'_ss3_original_trajectory_check'):D._ss3_original_trajectory_check=D.trajectory_check
def all_pair_trajectory_check(s,frames,margin):
 """Every body pair is certified; the legacy checker only handles two."""
 from itertools import combinations
 bs=s['bodies']
 if len(bs)<=2:return D._ss3_original_trajectory_check(s,frames,margin)
 rows=[]
 for pair in combinations(bs,2):
  ids={b['id'] for b in pair};ss=dict(s,bodies=list(pair))
  ff=[dict(t=f['t'],poses={k:v for k,v in f['poses'].items() if k in ids}) for f in frames]
  rows.append(D._ss3_original_trajectory_check(ss,ff,margin))
 q=dict(rows[0]);q.update(accepted=all(z['accepted'] for z in rows),lower_clearance=min(z['lower_clearance'] for z in rows),max_outside_area=max(z['max_outside_area'] for z in rows),pair_lower=min(z['pair_lower'] for z in rows),gate_lower=min(z['gate_lower'] for z in rows),pair_hits=sum(z['pair_hits'] for z in rows),gate_hits=sum(z['gate_hits'] for z in rows),speed_ok=all(z['speed_ok'] for z in rows),endpoints_ok=all(z['endpoints_ok'] for z in rows),all_pair_checks=rows,method='All pairwise projections; every wall, gate and unordered body pair receives the existing continuous certificate.')
 q['body_checks']=list({b['id']:b for z in rows for b in z['body_checks']}.values());q['gate_hits']=sum(z['gate_hits'] for z in rows)//(len(bs)-1)
 return q
D.trajectory_check=all_pair_trajectory_check

def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def canonical(v):
 if isinstance(v,float):
  if not math.isfinite(v):raise ValueError('nonfinite number')
  return int(v) if v.is_integer() else v
 if isinstance(v,(tuple,list)):return [canonical(z) for z in v]
 if isinstance(v,dict):return {k:canonical(v[k]) for k in sorted(v)}
 return v
def dumps(v):return json.dumps(canonical(v),ensure_ascii=False,separators=(',',':'),allow_nan=False)
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(dumps(v),encoding='utf8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def world_pose(p):
 if set(p)!={'x','y','theta_deg'} or any(type(v) not in [int,float] or not math.isfinite(v) for v in p.values()):raise ValueError('bad pose')
def fixed_scene(s):return {k:deepcopy(s[k]) for k in ['kind','world_size','body_vertices','start','goal','bodies','limits'] if k in s}
def get_layout(s):return {'free':deepcopy(s['free']),'gates':deepcopy(s.get('gates',[]))}
def bodies(s):
 if 'bodies' in s:return s['bodies']
 return [{'id':'A','vertices':s['body_vertices'],'start':s['start'],'goal':s['goal']}]
def assemble(f,l):
 if not isinstance(l,dict) or set(l)!={'free','gates'}:raise ValueError('layout keys must be exactly free,gates')
 if len(dumps(l))>500000:raise ValueError('layout resource limit:500000 characters')
 s=deepcopy(f);s.update(deepcopy(l));w=s['world_size']
 if not (0<w<=60):raise ValueError('unsupported world')
 g=shape(l['free'])
 if g.geom_type not in ['Polygon','MultiPolygon'] or not g.is_valid or g.is_empty or g.area<=0:raise ValueError('invalid free geometry; no automatic repair')
 if not box(0,0,w,w).covers(g):raise ValueError('outside world')
 if not isinstance(l['gates'],list) or len(l['gates'])>12:raise ValueError('bad gates')
 if s['kind']=='static' and l['gates']:raise ValueError('static scene cannot contain timed gates')
 for b in bodies(s):
  v=Polygon(b['vertices'])
  if not v.is_valid or v.area<=0:raise ValueError('invalid body')
  world_pose(b['start']);world_pose(b['goal'])
 for z in l['gates']:
  if set(z)!={'polygon','open_intervals'}:raise ValueError('invalid gate fields')
  p=shape(z['polygon'])
  if p.geom_type not in ['Polygon','MultiPolygon'] or p.is_empty or not p.is_valid or not g.buffer(1e-8).covers(p):raise ValueError('invalid gate polygon')
  if not isinstance(z['open_intervals'],list) or not z['open_intervals']:raise ValueError('missing gate schedule')
  prev=-1
  for ab in z['open_intervals']:
   if len(ab)!=2:raise ValueError('bad interval')
   a,b=ab
   if not (0<=a<b<=s['limits']['deadline']) or a<prev:raise ValueError('invalid or overlapping gate interval')
   prev=b
 return s

def route_check(s,answer,margin):
 """Check the provided motion only, never infer unsolvability from rejection."""
 try:
  if s['kind']=='static':
   if set(answer)!={'poses'} or not 2<=len(answer['poses'])<=5000:raise ValueError('bad poses schema')
   for p in answer['poses']:world_pose(p)
   poses=answer['poses']
   def equal(a,b):return math.hypot(a['x']-b['x'],a['y']-b['y'])<1e-7 and abs((a['theta_deg']-b['theta_deg']+180)%360-180)<1e-7
   if not equal(poses[0],s['start']) or not equal(poses[-1],s['goal']):return dict(status='violated',reason='route_endpoints')
   q=E.route_certificate(s,poses,margin)
   if q['accepted']:return dict(status='valid',certificate=q)
   return dict(status='violated' if q['max_outside_area']>1e-7 else 'unknown',reason='collision' if q['max_outside_area']>1e-7 else 'clearance_not_certified',certificate=q)
  if set(answer)!={'frames'} or not 2<=len(answer['frames'])<=5000:raise ValueError('bad frames schema')
  if len(bodies(s))>3:return dict(status='unknown',reason='dynamic_certifier_supports_at_most_three_bodies')
  frames=answer['frames'];ids={b['id'] for b in bodies(s)}
  if frames[0]['t']!=0 or frames[-1]['t']>s['limits']['deadline']:return dict(status='violated',reason='clock_or_deadline')
  for i,f in enumerate(frames):
   if set(f)!={'t','poses'} or set(f['poses'])!=ids or not math.isfinite(f['t']):raise ValueError('frame schema')
   for p in f['poses'].values():world_pose(p)
   if not i:continue
   dt=f['t']-frames[i-1]['t']
   if dt<=0:return dict(status='violated',reason='non_increasing_clock')
   for b in bodies(s):
    a=frames[i-1]['poses'][b['id']];z=f['poses'][b['id']]
    if math.hypot(a['x']-z['x'],a['y']-z['y'])>s['limits']['linear_speed']*dt+1e-7 or abs(a['theta_deg']-z['theta_deg'])>s['limits']['angular_speed']*dt+1e-7:return dict(status='violated',reason='speed_limit')
  # Legacy dynamic checker uses shortest angular bounds: split all explicit
  # rotations to <90 degrees before reusing it, preserving the actual motion.
  refined=[frames[0]]
  for a,b in zip(frames,frames[1:]):
   n=max(1,math.ceil(max(abs(b['poses'][j]['theta_deg']-a['poses'][j]['theta_deg']) for j in ids)/60))
   for k in range(1,n+1):refined.append({'t':a['t']+(b['t']-a['t'])*k/n,'poses':{j:E.interpolate(a['poses'][j],b['poses'][j],k/n) for j in ids}})
  ss=deepcopy(s)
  for b in ss['bodies']:
   a=frames[0]['poses'][b['id']];z=frames[-1]['poses'][b['id']]
   for key,p in [('start',a),('goal',z)]:
    ref=b[key]
    if math.hypot(p['x']-ref['x'],p['y']-ref['y'])>1e-7 or abs((p['theta_deg']-ref['theta_deg']+180)%360-180)>1e-7:return dict(status='violated',reason='route_endpoints')
    b[key]=dict(p)
  q=D.trajectory_check(ss,refined,margin)
  if q['accepted']:return dict(status='valid',certificate=q)
  definite=q['max_outside_area']>1e-7 or not q['endpoints_ok']
  return dict(status='violated' if definite else 'unknown',reason='collision_or_endpoints' if definite else 'clearance_not_certified',certificate=q)
 except (ValueError,KeyError,TypeError,IndexError) as e:return dict(status='format_error',reason=str(e))
