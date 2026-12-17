# SPDX-License-Identifier: Apache-2.0
"""One layout plus one motion. Public, per-condition verification, without ID-dependent decisions."""
import math
from shapely.geometry import shape,box,Polygon,Point,mapping
from shapely.ops import unary_union
from common import route_check, E
from collections import Counter
import score, joint_predicates as t, dev_predicates, branch_search, public_search
import eligibility, refine

def poly(g):
 if g.geom_type=='Polygon':yield g
 elif hasattr(g,'geoms'):
  for h in g.geoms:yield from poly(h)

def support(s,margin):
 if s['free']['type'] in ('Polygon','MultiPolygon'):return s
 g=shape(s['free'])
 u=unary_union(list(poly(g)))
 if margin<=0 or not g.is_valid or u.is_empty or not g.covers(u) or abs(g.area-u.area)>=1e-8 or g.difference(u).area:
  raise RuntimeError('invalid restricted region')
 return dict(s,free=mapping(u))

plan=t.base_plan
def clipped(s,margin,**kw):return plan(support(s,margin),margin,**kw)
def clipped_check(s,answer,margin):return route_check(support(s,margin),answer,margin)
t.base_plan=clipped
t.route_check=clipped_check

def notch(s,c,paired):
 v=s['body_vertices'];ep=s[c['endpoint']]
 f=shape(s['free']);body=E.footprint(v,ep)
 r=E.footprint(list(box(*c['bounds']).exterior.coords)[:-1],ep)
 patch=r.difference(body)
 if not f.covers(body):return dict(type=c['type'],status='violated',reason='raw_endpoint_collision')
 if not paired:
  area=patch.difference(f).area
  return dict(type=c['type'],status='valid' if area>1e-9 else 'violated',counterfactual_overlap=area)
 # The new post must be a bounded obstacle distinct from the initial two obstacles.
 world=box(0,0,s['world_size'],s['world_size'])
 posts=[p for p in poly(world.difference(f)) if p.disjoint(world.boundary)
        and not any(p.covers(Point(pt)) for pt in paired['post_centers'])]
 area=max((patch.intersection(p).area for p in posts),default=0.)
 return dict(type=c['type'],status='valid' if area>1e-9 else 'violated',counterfactual_overlap=area,independent_post=True)

def judge(spec,a,budget=300):
 fixed=spec['fixed'];conditions=spec['conditions']
 eligibility.validate(fixed,a)
 for memo in (t.BRANCH_CACHE,t.LOOP_CACHE,t.STRUCTURE_CACHE,t.ISLAND_CACHE,dev_predicates.CACHE):memo.clear()
 pair=next((q for q in conditions if q['type']=='paired_cavity_first_escape'),None)
 def check(s,q,full,margin,seconds):
  if q['type']=='filled_notch_required':return notch(s,q,pair)
  return t.condition_check(s,q,full,margin,seconds)
 score.condition_check=check
 score.plan=branch_search.public_plan if any(q['type'] in t.HANDLERS for q in conditions) else public_search.public_plan_timed
 try:h=score.score_g(fixed,conditions,a['layout'],a['answer'],budget=budget)
 finally:score.condition_check=t.condition_check
 checks=h.get('conditions',[]);rr=h.get('submitted_route',{})
 if 'evaluator_error' in {h['status'],rr.get('status')} or any(x['status']=='evaluator_error' for x in checks):
  raise RuntimeError('verification failed internally: '+str([x.get('reason') for x in checks if x['status']=='evaluator_error'])[:135])
 if h['status']=='format_error' or rr.get('status')=='format_error':
  raise ValueError(h.get('reason',rr.get('reason','bad geometry or route')))
 if h['status'] in ('valid','unknown') and (rr.get('status') not in ('valid','unknown','violated') or len(checks)!=len(conditions)):
  raise RuntimeError('incomplete condition results')
 z=refine.further(spec,a,h)
 states=z.get('outcomes',{});counts=Counter(q['type']for q in conditions)
 out=[]
 for j,x in enumerate(checks,1):
  p=conditions[j-1];k=x['type']
  if p['type']!=k:raise RuntimeError('condition order')
  label=k if counts[k]==1 else f'{k}@{j}'
  proof=z['proof'].get(label,{})
  method=proof.get('kind',proof.get('method',''))
  if k=='two_branch_four_clock_structure':method=x.get('certificate',{}).get('lower_solution',{}).get('method','')
  out.append(dict(index=j,type=k,at=p.get('at'),status=states.get(label,x['status']),method=method))
 layout=z['layout'];route=z['route']
 if layout=='valid' and route not in ('valid','violated','unknown'):raise RuntimeError('missing route result')
 if layout=='valid' and not all(x['status']=='valid' for x in out):raise RuntimeError('inconsistent evidence')
 pending=layout=='unknown' or (layout=='valid' and route=='unknown')
 passed=layout=='valid' and route=='valid'
 row=dict(status='valid' if passed else 'unknown' if pending else 'violated',layout_status=layout,route_status=route,
          pending=pending,JSR=100.*passed,FLSR=100.*(layout=='valid'),conditions=out)
 if not passed:row['reason']=h.get('reason')or rr.get('reason')or next((x['type']for x in out if x['status']!='valid'),'not_certified')
 return row
