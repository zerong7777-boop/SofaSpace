# SPDX-License-Identifier: Apache-2.0
"""Post-search refinements. Input: public contract, participant submission, first-pass result. No IDs or stored answers."""
from common import assemble,route_check,shape,mapping,box,Polygon,E
from shapely.geometry import Point,LineString
from planner import unwrap,schedule_global_offset
import math,itertools,numpy as np
from copy import deepcopy
def ok(r):return r.get('status')=='valid'
def P(x,y,t):return dict(x=float(x),y=float(y),theta_deg=float(t))
def dist(p,q):
 return math.hypot(p['x']-q['x'],p['y']-q['y'])+.04*abs((p['theta_deg']-q['theta_deg']+180)%360-180)
def cert(s,ps,d):
 r=route_check(s,dict(poses=ps),d)
 return ok(r)
def clear(s,p,d):
 f=shape(s['free']);b=E.footprint(s['body_vertices'],p)
 return f.covers(b) and f.boundary.distance(b)>=d-1e-10
def spliced(path,j,sub):
 # Attach a detour and return at the same pose modulo full turns. Last check replays all segments.
 return unwrap(path[:j+1]+sub+path[j:])
def verify_ring(s,c,d,i,path):
 holes=sorted((Polygon(h)for h in shape(s['free']).interiors),key=lambda p:p.centroid.x)
 if len(holes)!=2 or len(path)<4 or dist(path[0],path[-1])>1e-7:return False
 seg=Polygon([(p['x'],p['y'])for p in path])
 if not seg.is_valid or seg.is_empty or seg.area<1e-6:return False
 if not seg.contains(holes[i].representative_point()) or seg.covers(holes[1-i].representative_point()):return False
 if seg.exterior.is_ccw!=bool(i):return False
 x,y,X,Y=seg.bounds
 if y<c['core_y_min']-1e-9 or (x<c['transfer_x']-1e-9 if i else X>c['transfer_x']+1e-9):return False
 return cert(dict(s,start=path[0],goal=path[-1]),path,d)
def circuit(s,c,d,i,ps):
 o=c['orbits'][i];cx,cy=o['center'];rx,ry=o['radii']
 # Try published orbit, then finer polygonal approximations and concentric variations.
 for xx,yy,n in [(rx,ry,j)for j in (24,48,96)]+[(r,r,60)for r in np.linspace(min(rx,ry),max(rx,ry),8)]+[(rx+u,ry+u,48)for u in (.10,-.10,.20,-.20,.30,-.30)]:
  for flip in [0,180]:
   path=[]
   for j in range(n+1):
    v=2*math.pi*j/n if i else math.pi-2*math.pi*j/n
    path.append(P(cx+xx*math.cos(v),cy+yy*math.sin(v),math.degrees(math.atan2(yy*math.cos(v),-xx*math.sin(v)))+(0 if i else 180)+flip))
   path[-1]=path[0].copy();path=unwrap(path)
   if not all(clear(s,p,d) for p in path):continue
   if not verify_ring(s,c,d,i,path):continue
   near=sorted((dist(a,b),j,k)for j,a in enumerate(ps)for k,b in enumerate(path[:-1]))
   for _,j,k in near[:48]:
    u=ps[j];b=path[k]
    if not cert(dict(s,start=u,goal=b),unwrap([u,b]),d):continue
    circ=unwrap(path[k:-1]+path[:k+1]);full=spliced(ps,j,circ)
    if cert(s,full,d) and verify_ring(s,c,d,i,full[j+1:j+1+len(circ)]):
     return dict(side=i,answer=dict(poses=full),subpath_start=j+1,npoints=len(circ),radii=[float(xx),float(yy)])
def double_loop(s,c,d,solution,prev):
 if not ok(solution):return
 # Preserve all original structural tests. No success from a route alone.
 if 'structural'in prev:
  if not upper_only(s,c,d,prev):return
 elif prev.get('reason')not in ('public_fixed_port_connector_unknown','closed_candidate_not_verified','whole_circuit_route_not_verified'):return
 ps=solution['answer']['poses']
 rows=[]
 for i in [0,1]:
  e=circuit(s,c,d,i,ps)
  if not e:return
  rows.append(e)
 return dict(method='certified_splice',circuits=rows)
def midlegs(s,c,d,solution,prev):
 # Find bracketing poses and insert a detour segment, retaining shared port turns.
 f=shape(s['free']);lo,hi=c['strip_y'];left,right=c['island_x'];w=s['world_size']
 ports=box(0,0,w,lo).union(box(0,hi,w,w))
 rows=[];paths=[]
 if ok(solution):paths.append(solution['answer']['poses'])
 paths.extend(x['answer']['poses']for x in prev.get('certificate',{}).get('routes',[])if ok(x))
 for name,domain,strip in [('left',ports.union(box(0,0,left,w)),(0,left)),('right',ports.union(box(right,0,w,w)),(right,w))]:
  cl=dict(s,free=mapping(f.intersection(domain)))
  def candidates():
   yield from paths
   for ps in paths:
    for gap in (1,2,3,4,5,6):
     for i in range(len(ps)-gap):
      j=i+gap;a,b=ps[i],ps[j]
      if min(a['y'],b['y'])>=lo or max(a['y'],b['y'])<=hi:continue
      for u in (.5,.4,.6,.35,.65):
       x=strip[0]+u*(strip[1]-strip[0])
       for th in dict.fromkeys([a['theta_deg'],b['theta_deg'],0,90]):
        yield unwrap(ps[:i+1]+[P(x,a['y'],th),P(x,b['y'],th)]+ps[j:])
  for j,q in enumerate(candidates()):
   if j>256:break
   if all(clear(cl,p,d)for p in q)and cert(cl,q,d)and cert(s,q,d):
    rows.append(dict(name=name,answer=dict(poses=q)));break
  if len(rows)<(1 if name=='left'else 2):return
 return dict(method='two_replayed_restricted_paths',routes=rows)
def prefix_align(s,c,d,solution,prev):
 from joint_motion import support
 rel=prev.get('certificate',{}).get('releases',[])
 if len(rel)!=2 or any(not ok(x) for x in rel):return
 if sorted(x['gate'] for x in rel)!=sorted(c['gate_indices']):return
 if prev['certificate']['necessary_time_lower_bound']<=prev['certificate']['available_time_upper_bound']+1e-9:return
 up=support(dict(s,free=mapping(shape(s['free']).intersection(shape(c['branch_domain'])))),d)
 for x in rel:
  rs=dict(up,gates=[g for j,g in enumerate(up['gates'])if j!=x['gate']])
  if not ok(route_check(rs,x['answer'],d)) or route_check(up,x['answer'],.01)['status']!='violated':return
 pre=deepcopy(up);b=pre['bodies'][0];b['goal']=c['entry_pose']
 a=b['start'];g=b['goal'];bid=b['id']
 for j in c['gate_indices']:
  gate=pre['gates'][j];xgate=shape(gate['polygon']).centroid.x
  if not min(a['x'],g['x'])<xgate<max(a['x'],g['x']):continue
  for lo,hi in gate['open_intervals']:
   for ratio in (1,.995,.98,.95):
    speed=pre['limits']['linear_speed']*ratio
    start=(lo+hi)*.5-abs(xgate-a['x'])/speed
    if start<=0:continue
    t=start+abs(a['x']-g['x'])/speed
    ans=dict(frames=[dict(t=0,poses={bid:a}),dict(t=start,poses={bid:P(a['x'],g['y'],g['theta_deg'])}),dict(t=t,poses={bid:g})])
    if ok(route_check(pre,ans,d)):return dict(method='slab_center_scheduling',prefix=ans,release_count=2)
def spare_bay(s,c,d):
 if 'bodies'not in s or len(s['bodies'])!=2:return
 lo,hi=c['strip_y'];f=shape(s['free']);w=s['world_size'];lane=(lo+hi)/2
 for sign in [1,-1]:
  h=hi if sign==1 else lo
  side=f.intersection(box(0,h,w,w)if sign>0 else box(0,0,w,h))
  if side.is_empty or side.area<1.:continue
  spans=f.intersection(LineString([(0,h+sign*.05),(w,h+sign*.05)]))
  for seg in ([spans] if not hasattr(spans,'geoms')else sorted(spans.geoms,key=lambda x:-x.length))[:3]:
   if seg.length<.5:continue
   x=seg.centroid.x
   depth= (side.bounds[3] -h if sign==1 else h-side.bounds[1])
   for u,v in [(.35,.76),(.33,.78),(.25,.78),(.38,.8),(.3,.72),(.35,.82)]:
    y=h+sign*depth*u;yp=h+sign*depth*v
    for a,b in itertools.permutations(s['bodies']):
     cur={o['id']:o['start']for o in s['bodies']};fs=[dict(t=0.,poses=cur)]
     def at(o,y,key='goal'):return P(x,y,o[key]['theta_deg'])
     def reach(o,pts):
      nonlocal cur
      for p in pts:
       q=cur[o['id']]
       dt=max(math.hypot(p['x']-q['x'],p['y']-q['y'])/s['limits']['linear_speed'],abs(p['theta_deg']-q['theta_deg'])/s['limits']['angular_speed'])
       if dt<1e-9:continue
       cur={**cur,o['id']:p};fs.append(dict(t=fs[-1]['t']+dt+.08,poses=cur))
     reach(a,[at(a,lane,'start'),at(a,y,'start'),at(a,y),at(a,yp)])
     reach(b,[at(b,lane,'start'),at(b,y,'start'),at(b,y),at(b,lane),b['goal']])
     reach(a,[at(a,lane),a['goal']])
     if ok(route_check(s,dict(frames=fs),d)):return dict(method='side_bay_park_turn_return',answer=dict(frames=fs))
def vertical_example(s,c,d,prev):
 # The public predicate excludes any vertical-band pose at the mandatory core cut.
 f=shape(s['free']);ymin=c['core_y_min']
 for i,r in enumerate(prev.get('structural',[])):
  if r['vertical_band_exclusion']['excluded']:continue
  x=c['orbits'][i]['center'][0]
  seg=f.intersection(LineString([(x,ymin),(x,s['world_size'])]))
  for q in ([seg] if not hasattr(seg,'geoms')else seg.geoms):
   if q.length<=0:continue
   for u in [.5,.53,.47,.58,.42,.6,.4]:
    y=q.bounds[1]+q.length*u
    for th in (90,270,87.01,92.99,267.01,272.99):
     p=P(x,y,th);b=E.footprint(s['body_vertices'],p)
     if b.bounds[1]>ymin and f.contains(b) and b.distance(f.boundary)>d+1e-6:
      return dict(method='vertical_pose_at_core_cut',pose=p,side=i,clearance=b.distance(f.boundary))
def upper_only(s,c,d,prev):
 if not prev.get('structural'):return False
 f=shape(s['free'])
 if not Polygon(s['body_vertices']).covers(Point(0,0)):return False
 for q in prev['structural']:
  if not q['structure'] or not q['vertical_band_exclusion']['excluded']:return False
  if q['mandatory']['must_cross_upper_cut']:continue
  at=q['mandatory']['reference_x_cut'];a,b=s['start']['x'],s['goal']['x']
  if not min(a,b)<at<max(a,b):return False
  # An interior material point must clear the free boundary by the full margin.
  section=f.intersection(LineString([(at,0),(at,s['world_size'])]))
  if section.is_empty or section.bounds[1]+d<=c['core_y_min']+1e-8:return False
 return True


def motion_refine(s,ans,d):
 # A single genuine violating pose suffices to reject the trajectory. A positive
 # certificate requires a lower bound over every subinterval. Check endpoints,
 # clocks, gates etc. in the original verifier first.
 if s['kind']=='static':
  tracks=[(s['body_vertices'],ans['poses'])]
 else:
  tracks=[(v['vertices'],[f['poses'][v['id']]for f in ans['frames']])for v in s['bodies']]
 f=shape(s['free']);minlb=float('inf');calls=0;inconclusive=False
 for idx,(v,ps)in enumerate(tracks):
  rad=max(math.hypot(x,y)for x,y in v)
  for j,(a,b)in enumerate(zip(ps,ps[1:])):
   move=math.hypot(a['x']-b['x'],a['y']-b['y'])+rad*math.radians(abs(a['theta_deg']-b['theta_deg']))
   stack=[(0.,1.,0)]
   while stack:
    l,r,depth=stack.pop();u=(l+r)*.5
    p={k:a[k]+(b[k]-a[k])*u for k in ('x','y','theta_deg')}
    fp=E.footprint(v,p)
    calls+=1
    if calls>60000:return
    sep=fp.distance(f.boundary)
    if sep<d-1e-8 or not f.covers(fp):
     return dict(status='violated',method='actual_clearance_shortfall',body=idx,edge=j,u=u,pose=p,margin=d,observed=sep)
    bound=sep-move*.5*(r-l)
    if bound>d+1e-8:
     minlb=min(bound,minlb);continue
    if depth>=19:
     inconclusive=True;continue
    stack+=[(u,r,depth+1),(l,u,depth+1)]
 if s['kind']=='static' and not inconclusive and minlb>d:
  return dict(status='valid',method='adaptive_continuous_margin',lower=minlb,calls=calls)
def endpoint_negative(s,d):
 f=shape(s['free'])
 for b in (s['bodies']if 'bodies'in s else [dict(vertices=s['body_vertices'],**s)]):
  for k in ('start','goal'):
   val=f.boundary.distance(E.footprint(b['vertices'],b[k]))
   if val<d-1e-8:return dict(method='mandatory_endpoint_too_close',endpoint=k,clearance=val,margin=d)
def further(contract,a,h):
 # Reuse only first-pass evidence computed from this raw response. No grade or reference layout is read.
 route=h.get('submitted_route',{}).get('status','not_evaluated')
 layout=h['status']
 out=dict(first_layout=layout,first_route=route,route=route,layout=layout,proof={})
 if layout not in ('valid','unknown','violated') or (layout!='unknown'and route!='unknown'):return out
 s=assemble(contract['fixed'],a['layout']);cs=contract['conditions']
 margin=next(c['clearance']for c in cs if c['type']=='complete_solution')
 if route=='unknown'and h['submitted_route'].get('reason')=='clearance_not_certified':
  hit=motion_refine(s,a['answer'],margin)
  if hit:out['proof']['submitted']=hit;out['route']=hit['status']
 if layout!='unknown':return out
 rows=h['conditions']
 if len(cs)!=len(rows):
  raise RuntimeError('Incomplete condition ledger: hold item for review')
 # An occurrence, not just its type, identifies a predicate. Preserve the public order.
 from collections import Counter
 totals=Counter(c['type'] for c in cs)
 full=h['solution'];states={}
 for index,(c,x) in enumerate(zip(cs,rows),1):
  typ=c['type']
  if x['type']!=typ:
   raise RuntimeError('Mismatched condition ledger: hold item for review')
  key=typ if totals[typ]==1 else f'{typ}@{index}'
  states[key]=x['status']
  if x['status']!='unknown':continue
  e=None;state='valid'
  if typ=='filled_notch_required':
   if 'counterfactual_overlap' in x:
    out.setdefault('notch_areas',{})[key]=x['counterfactual_overlap']
   continue
  if typ=='complete_solution':
   e=endpoint_negative(s,margin)
   if e:state='violated'
   else:
    swap=next((q for q in cs if q['type']=='single_lane_identified_order_swap'),None)
    if swap:e=spare_bay(s,swap,margin)
    if e:full=dict(status='valid',answer=e['answer'])
  if typ=='serial_two_closed_circuits':
   e=vertical_example(s,c,margin,x)
   if e:state='violated'
   else:
    e=double_loop(s,c,margin,full,x)
    if not e:
     import circuits
     e=circuits.gap_proof(s,c,margin)
     if e:state='violated'
     else:e=circuits.prove_positive(s,c,margin,a['answer'],full.get('answer'))
  if typ=='two_complete_island_detours':e=midlegs(s,c,margin,full,x)
  if typ=='branch_window_chain':e=prefix_align(s,c,margin,full,x)
  if e:
   out['proof'][key]=e
   states[key]=state
 def combine(ss):
  if 'violated'in ss.values():return 'violated'
  if all(v=='valid' for v in ss.values()):return 'valid'
  return 'unknown'
 out['layout']=combine(states)
 out['outcomes']=states
 return out
def points(layout,route):
 if 'evaluator_error' in (layout,route):raise RuntimeError('Verifier error: withhold score')
 if route not in ('valid','violated','unknown'):return 0
 return int(layout=='valid')*(10+90*int(route=='valid'))

