# SPDX-License-Identifier: Apache-2.0
"""Candidate-layout G/GP/R scoring. No private reference is used for G or GP.
Conservative sufficient proof failure is UNKNOWN, never a claim of unsolvability.
"""
from common import *
from planner import plan
from certificates import connected,heading_band_superset,cover_cut
from shapely.ops import unary_union
import time,argparse

VERSION='sofaspace-public-layout-verifier-2'
DEFAULT_BUDGET=90.

def static_main(s):
 if s['kind']=='static':return s
 b=bodies(s)[0]
 return dict(kind='static',world_size=s['world_size'],free=s['free'],body_vertices=b['vertices'],start=b['start'],goal=b['goal'])
def xy(p):return [p['x'],p['y']]
def result(typ,status,**kw):return dict(type=typ,status=status,**kw)
def crossing_counterexample(route,c):
 axis=c['axis'];at=c['at']
 for a,b in zip(route,route[1:]):
  if (a[axis]-at)*(b[axis]-at)>0 or a[axis]==b[axis]:continue
  z=E.interpolate(a,b,(at-a[axis])/(b[axis]-a[axis]));angle=z['theta_deg']
  for lo,hi in c['forbidden']:
   if any(lo<=angle+360*k<=hi for k in range(-4,5)):return z
 return None

def condition_check(s,c,full,margin,seconds):
 typ=c['type'];ss=static_main(s);free=shape(s['free']);v=ss['body_vertices'];a=ss['start'];g=ss['goal']
 path=(full.get('answer') or {}).get('poses',[])
 if not path and 'frames' in full.get('answer',{}):path=[f['poses'][bodies(s)[0]['id']] for f in full['answer']['frames']]
 if typ=='complete_solution':return result(typ,full['status'],reason=full.get('reason'),witness=full.get('answer'))
 if typ=='single_lane_swap_requires_side_space':
  bs=bodies(s)
  if s['kind']=='static'or len(bs)!=2:return result(typ,'format_error',reason='two_identified_moving_bodies_required')
  lo,hi=c['strip_y'];strip=box(0,lo,s['world_size'],hi);zone=shape(c['side_zone']);allowed=strip.union(zone)
  if free.difference(allowed).area>1e-8:return result(typ,'violated',reason='layout_has_bypass_outside_declared_strip_and_side_zone')
  radii=c['radii'];checks=[]
  for b in bs:
   r=radii[b['id']];inside=r>0 and Polygon(b['vertices']).covers(Point(0,0).buffer(r/math.cos(math.pi/128),quad_segs=32))
   single=dict(kind='static',world_size=s['world_size'],free=mapping(free.intersection(strip)),body_vertices=b['vertices'],start=b['start'],goal=b['goal']);q=route_check(single,dict(poses=[b['start'],b['goal']]),margin)
   checks.append(dict(id=b['id'],radius=r,material_disk_certified=inside,alone_in_strip=q['status']))
  reverse=(bs[0]['start']['x']-bs[1]['start']['x'])*(bs[0]['goal']['x']-bs[1]['goal']['x'])<0
  bound=2*sum(radii[b['id']]for b in bs);yes=reverse and hi-lo<bound-1e-7 and all(q['material_disk_certified']and q['alone_in_strip']=='valid'for q in checks)
  return result(typ,'valid'if yes else 'unknown',certificate=dict(individual_checks=checks,x_order_reverses=reverse,strip_width=hi-lo,two_disk_no_passing_threshold=bound,conclusion='Some material of at least one identified body must leave the base strip during exchange.'if yes else 'Sufficient no-passing criterion not established.'))
 if typ=='critical_heading_requires_escape':
  if s['kind']!='static':return result(typ,'format_error',reason='escape_contract_is_static')
  # A continuous 0 -> 180 degree attitude must hit 90 or 270 modulo 360.
  # For x_ref >= cut every material point lies right of cut+min_x(theta).
  # If that whole remaining free region has less vertical span than the body,
  # no such critical attitude is feasible there. Both winding directions matter.
  cut=c['reference_x_cut'];same_angles=abs((a['theta_deg']+180)%360-180)<1e-7 and abs(g['theta_deg']%360-180)<1e-7
  if not same_angles or min(a['x'],g['x'])<=cut:return result(typ,'format_error',reason='escape_contract_requires_right_side_0_to_180_endpoints')
  probe=route_check(ss,dict(poses=[a,g]),margin)
  if probe['status']=='valid':return result(typ,'violated',counterexample=[a,g],reason='direct_flip_without_escape_is_feasible')
  if full['status']=='valid' and path and all(q['x']>=cut for q in path):return result(typ,'violated',counterexample=path,reason='complete_certified_route_avoids_escape')
  checks=[];w=s['world_size']
  for theta in [90,270]:
   poly=E.footprint(v,E.pose(0,0,theta));xmin,ymin,xmax,ymax=poly.bounds;guard=cut+xmin;region=free.intersection(box(guard,-w,2*w,2*w));span=0 if region.is_empty else region.bounds[3]-region.bounds[1];height=ymax-ymin
   checks.append(dict(theta_deg=theta,reference_min_x=cut,all_material_min_x=guard,remaining_free_y_span=span,body_y_span=height,excluded=height>span+1e-7))
  yes=all(z['excluded']for z in checks)
  return result(typ,'valid' if yes else 'unknown',certificate=dict(critical_heading_checks=checks,continuous_orientation_circle_separation=True,conclusion='Every complete route must visit x_ref below the cut, then cross it again to return to the goal.' if yes else 'The sufficient global span test has not certified the required escape.'))
 if typ=='specified_shortcut':
  probe=c['probe'];q=route_check(dict(ss,start=probe['poses'][0],goal=probe['poses'][-1]),probe,.01)
  hit=q.get('certificate',{}).get('max_outside_area',0)>1e-7
  return result(typ,'valid' if hit else 'violated' if q['status']=='valid' else 'unknown',probe_check=q,scope='Only the explicitly provided counterfactual motion is excluded, not all routes.')
 if typ in ['material_retreat','material_section_sequence']:
  from shapely.geometry import LineString
  pt=c.get('anchor',[0,0]);inside=Polygon(v).covers(Point(*pt))
  def material(p):
   t=math.radians(p['theta_deg']);return [p['x']+math.cos(t)*pt[0]-math.sin(t)*pt[1],p['y']+math.sin(t)*pt[0]+math.cos(t)*pt[1]]
  aa,gg=material(a),material(g);w=s['world_size']
  if typ=='material_retreat':
   domain=box(c['at'],0,w,w) if c['axis']=='x' else box(0,c['at'],w,w)
   yes=inside and domain.covers(Point(*aa)) and domain.covers(Point(*gg)) and not connected(free.intersection(domain),aa,gg)
   if yes:return result(typ,'valid',certificate={'actual_material_point':pt,'restricted_point_space_disconnected':True})
   shortcut=route_check(dict(ss,free=mapping(free.intersection(domain))),dict(poses=[a,g]),margin)
   return result(typ,'violated' if shortcut['status']=='valid' else 'unknown',counterexample=[a,g] if shortcut['status']=='valid' else None)
  checks=[];axis=c['axis'];ix=0 if axis=='x' else 1;lo,hi=sorted([aa[ix],gg[ix]])
  for at,side in zip(c['cuts'],c['sides']):
   sec=free.intersection(LineString([(0,at),(w,at)] if axis=='y' else [(at,0),(at,w)]));bounds=list(sec.bounds)
   small=side in ['left','below'];index=(2 if small else 0) if axis=='y' else (3 if small else 1)
   ok=not sec.is_empty and (bounds[index]<=c.get('left_max',10)+1e-8 if small else bounds[index]>=c.get('right_min',20)-1e-8)
   checks.append(dict(at=at,side=side,bounds=bounds,passed=ok and lo<at<hi))
  return result(typ,'valid' if inside and checks and all(z['passed'] for z in checks) else 'unknown',certificate={'sections':checks,'crossing_order':'ascending' if aa[ix]<gg[ix] else 'descending'})
 if typ in ['shape_required_at_start','filled_notch_required']:
  ep=a if typ=='shape_required_at_start' or c.get('endpoint')=='start' else g
  raw=E.footprint(v,ep)
  if not free.covers(raw):return result(typ,'violated',reason='raw_endpoint_collision')
  filled=Polygon(v).convex_hull if typ=='shape_required_at_start' else Polygon(v).union(box(*c['bounds']))
  if filled.geom_type!='Polygon':return result(typ,'format_error',reason='filled_body_disconnected')
  overlap=E.footprint(list(filled.exterior.coords)[:-1],ep).difference(free).area
  return result(typ,'valid' if overlap>.1 else 'violated' if overlap<1e-9 else 'unknown',counterfactual_overlap=overlap)
 if typ=='direct_motion_blocked':
  if s['kind']!='static':return result(typ,'unknown',reason='direct_motion_contract_is_static')
  witness={'poses':[a,g]};q=route_check(s,witness,.01)
  overlap=q.get('certificate',{}).get('max_outside_area',0)
  return result(typ,'valid' if overlap>1e-7 else 'violated' if q['status']=='valid' else 'unknown',direct_motion_check=q,scope='Only the fixed endpoint linear interpolation is excluded; no shortest-path or global impossibility claim.')
 if typ=='heading_cut':
  crossed=(a[c['axis']]-c['at'])*(g[c['axis']]-c['at'])<0
  if not crossed:return result(typ,'violated',reason='fixed_endpoints_do_not_force_cut')
  for lo,hi in c['forbidden']:
   for theta in [lo,(lo+hi)/2,hi]:
    for cross in np.linspace(0,s['world_size'],61):
     pose={'x':c['at'] if c['axis']=='x' else float(cross),'y':float(cross) if c['axis']=='x' else c['at'],'theta_deg':theta}
     if free.covers(E.footprint(v,pose)):return result(typ,'violated',counterexample_pose=pose,reason='forbidden_heading_feasible_on_cut')
  q=cover_cut(ss,c['axis'],c['at'],c['forbidden'],max_cells=30000)
  if q['excluded']:return result(typ,'valid',certificate=q)
  witness=crossing_counterexample(path,c) if path else None
  return result(typ,'violated' if witness else 'unknown',certificate=q,counterexample=witness)
 if typ in ['retreat','retreat_disk']:
  axis=c['axis'];at=c['at'];less=c['direction']=='less';w=s['world_size'];origin=Point(0,0)
  # Derive an actual material disk when the contract only names the reference
  # point. This excludes point-only boundary bridges without treating touching
  # polygons as disconnected or inventing extra clearance requirements.
  radius=c.get('radius',min(.6,Polygon(v).boundary.distance(origin)*.98) if Polygon(v).contains(origin) else 0)
  domain=box(at,0,w,w) if axis=='x' and less else box(0,0,at,w) if axis=='x' else box(0,at,w,w) if less else box(0,0,w,at)
  if radius and not Polygon(v).covers(Point(0,0).buffer(radius/math.cos(math.pi/128),quad_segs=32)):return result(typ,'unknown',reason='inscribed_disk_not_certified')
  optimistic=free.buffer(-radius).intersection(domain)
  disconnected=not connected(optimistic,xy(a),xy(g)) and all(domain.covers(Point(*xy(p))) for p in [a,g])
  if disconnected:return result(typ,'valid',certificate={'optimistic_disconnected':True,'radius':radius})
  no_cross=path and all(p[axis]>=at if less else p[axis]<=at for p in path)
  return result(typ,'violated' if no_cross else 'unknown',counterexample=path if no_cross else None)
 if typ in ['blocked_branch','material_branch']:
  radius=c['radius'];pt=c.get('material_point',[0,0]);inside=Polygon(v).covers(Point(*pt).buffer(radius/math.cos(math.pi/128),quad_segs=32));domain=box(*c['domain'])
  def material(p):
   t=math.radians(p['theta_deg']);return [p['x']+math.cos(t)*pt[0]-math.sin(t)*pt[1],p['y']+math.sin(t)*pt[0]+math.cos(t)*pt[1]]
  start=c['entry'] if typ=='blocked_branch' else material(c['entry_pose']);end=c['exit'] if typ=='blocked_branch' else material(g)
  valid=inside and domain.covers(Point(*start)) and domain.covers(Point(*end)) and not connected(free.buffer(-radius).intersection(domain),start,end)
  if valid:return result(typ,'valid',certificate={'material_disk_inside_body':inside,'restricted_disk_disconnected':True})
  # A submitted-layout-only witness can disprove the restricted branch claim.
  # For center-disk contracts use a physically feasible heading at the entrance;
  # for off-center contracts its fixed entry pose is part of the public contract.
  starts=[c['entry_pose']] if typ=='material_branch' else [dict(x=c['entry'][0],y=c['entry'][1],theta_deg=theta) for theta in [a['theta_deg'],g['theta_deg'],0,90,180,270]]
  for entry in starts:
   endpose=g if typ=='material_branch' else dict(x=c['exit'][0],y=c['exit'][1],theta_deg=entry['theta_deg'])
   witness=[entry,endpose];q=route_check(dict(ss,start=entry,goal=endpose),{'poses':witness},margin)
   # Equal headings make material motion a straight segment inside convex domain.
   if q['status']=='valid' and entry['theta_deg']==endpose['theta_deg'] and all(domain.covers(Point(*material(p))) for p in witness):return result(typ,'violated',counterexample=witness)
  return result(typ,'unknown',certificate={'material_disk_inside_body':inside,'restricted_disk_disconnected':False})
 if typ=='reachable_alternative_entry':
  q=plan(dict(ss,goal=c['entry_pose']),margin,seconds=max(0,seconds))
  return result(typ,q['status'],witness=q.get('answer'),reason=q.get('reason'))
 if typ=='shape_required':
  raw=E.footprint(v,g);hull=raw.convex_hull;overlap=hull.difference(free).area
  if not free.covers(raw):return result(typ,'violated',reason='concave_body_goal_collision')
  return result(typ,'valid' if overlap>.1 else 'violated' if overlap<1e-9 else 'unknown',hull_goal_overlap=overlap)
 if typ=='transit_heading':
  if not c.get('instant_heading_switch_relaxation'):return result(typ,'unknown',reason='ambiguous_transit_contract_requires_explicit_switching_relaxation')
  half=c.get('heading_neighbourhood_half_width_deg',3)
  sets=[heading_band_superset(ss,t,half) for t in c['forbidden_headings']]
  if not connected(unary_union(sets),xy(a),xy(g)):return result(typ,'valid',certificate={'conservative_heading_band_superset_disconnected':True,'half_width':half})
  pieces=max(1,math.ceil(half/.5));small=half/pieces
  refined=[heading_band_superset(ss,t-half+(2*j+1)*small,small) for t in c['forbidden_headings'] for j in range(pieces)]
  if not connected(unary_union(refined),xy(a),xy(g)):return result(typ,'valid',certificate={'refined_heading_band_superset_disconnected':True,'half_width':half,'sub_band_half_width':small})
  for heading in c['forbidden_headings']:
   first=dict(a,theta_deg=heading);last=dict(g,theta_deg=heading)
   witness=route_check(dict(ss,start=first,goal=last),{'poses':[first,last]},margin)
   if witness['status']=='valid':return result(typ,'violated',reason='constant_heading_translation_connects_under_switching_relaxation',counterexample=[first,last])
  for axis in ['x','y']:
   if abs(a[axis]-g[axis])<3:continue
   for frac in [.35,.5,.65]:
    cut=a[axis]+frac*(g[axis]-a[axis]);q=cover_cut(ss,axis,cut,[(t-half,t+half) for t in c['forbidden_headings']],max_cells=12000)
    if q['excluded']:return result(typ,'valid',certificate=q)
  if path:
   # A whole certified route staying in one band is a conclusive counterexample.
   for center in c['forbidden_headings']:
    if all(abs((z['theta_deg']-center+180)%360-180)<=half for z in path):return result(typ,'violated',counterexample=path)
  return result(typ,'unknown',reason='heading_necessity_not_certified')
 if typ=='C06_fixed_auxiliary':
  bs=bodies(s)
  if not 2<=len(bs)<=3:return result(typ,'format_error',reason='C06 requires two or three bodies')
  aux=next((b for b in bs[1:] if b['id']==c.get('body_id',bs[1]['id'])),None)
  if aux is None:return result(typ,'format_error',reason='auxiliary_id_missing')
  r=c.get('radius',.6);inside=Polygon(v).covers(Point(0,0).buffer(r/math.cos(math.pi/128),quad_segs=32))
  optimistic=free.buffer(-r).difference(E.footprint(aux['vertices'],aux['start']).buffer(r))
  cut=inside and not connected(optimistic,xy(a),xy(g))
  if cut:return result(typ,'valid',certificate={'inscribed_disk':r,'fixed_auxiliary_optimistic_disconnected':True})
  candidate=dict(ss,free=mapping(free.difference(E.footprint(aux['vertices'],aux['start']))))
  q=plan(candidate,margin,seconds=max(0,seconds))
  return result(typ,'violated' if q['status']=='valid' else 'unknown',counterexample=q.get('answer'))
 if typ=='C07_gate_separator':
  if len(s['gates'])<c.get('min_gates',1):return result(typ,'violated',reason='missing_required_gate')
  distinct=[]
  for gate in s['gates']:
   pg=shape(gate['polygon'])
   if not any(pg.equals(old) for old in distinct):distinct.append(pg)
  if len(distinct)<c.get('min_gates',1):return result(typ,'violated',reason='missing_distinct_gate_geometries')
  if c.get('each_gate_separates'):
   checks=[not connected(free.difference(shape(z['polygon'])),xy(a),xy(g)) for z in s['gates']]
   if all(checks) and Polygon(v).covers(Point(0,0)):return result(typ,'valid',certificate={'each_closed_gate_point_space_disconnected':checks})
   return result(typ,'unknown',reason='individual_gate_separation_not_certified',checks=checks)
  closed=free.difference(unary_union([shape(z['polygon']) for z in s['gates']]))
  if Polygon(v).covers(Point(0,0)) and not connected(closed,xy(a),xy(g)):return result(typ,'valid',certificate={'closed_gate_point_space_disconnected':True})
  q=plan(dict(ss,free=mapping(closed)),margin,seconds=max(0,seconds))
  return result(typ,'violated' if q['status']=='valid' else 'unknown',counterexample=q.get('answer'))
 if typ=='early_window_too_short':
  i=c['gate_index']
  if i>=len(s['gates']):return result(typ,'violated',reason='missing_gate')
  gate=s['gates'][i];pg=shape(gate['polygon']);lo,_,hi,_=pg.bounds;r=c['radius'];window=c['window'];w=s['world_size']
  inside=Polygon(v).covers(Point(0,0).buffer(r/math.cos(math.pi/128),quad_segs=32))
  # Require the complete free-space slab, not just a bounding-box width.
  slab=free.intersection(box(lo,0,hi,w));full_slab=slab.symmetric_difference(pg).area<1e-8
  endpoints=(a['x']<lo-r and g['x']>hi+r) or (g['x']<lo-r and a['x']>hi+r)
  bound=(hi-lo+2*r)/s['limits']['linear_speed'];registered=window in gate['open_intervals']
  yes=inside and full_slab and endpoints and registered and bound>window[1]-window[0]+1e-8
  return result(typ,'valid' if yes else 'unknown',certificate={'material_disk_crossing_time_lower_bound':bound,'complete_free_slab':full_slab,'endpoints_force_crossing':endpoints,'window_registered':registered})
 if typ=='timing_active':
  horizon=s['limits']['deadline']
  if not s['gates'] or all(sum(b-a for a,b in gate['open_intervals'])>=horizon-1e-9 for gate in s['gates']):return result(typ,'violated',reason='no_closed_interval')
  if c.get('each_gate_active'):
   if any(sum(b-a for a,b in gate['open_intervals'])>=horizon-1e-9 for gate in s['gates']):return result(typ,'violated',reason='an_individually_required_gate_is_always_open')
   releases=[];beg=time.perf_counter()
   for i,gate in enumerate(s['gates']):
    relaxed=dict(s,gates=[z for j,z in enumerate(s['gates']) if j!=i]);q=plan(relaxed,margin,seconds=max(0,seconds-(time.perf_counter()-beg)))
    if q['status']!='valid':return result(typ,'unknown',reason='individual_gate_release_not_found',gate_index=i,releases=releases)
    found=None
    for delay in [0,1,2,4,6,8,12]:
     frames=q['answer']['frames'];trial={'frames':frames if delay==0 else [deepcopy(frames[0])]+[dict(t=f['t']+delay,poses=f['poses']) for f in frames]}
     good=route_check(relaxed,trial,margin)
     if good['status']!='valid':continue
     bad=route_check(s,trial,.01)
     if bad.get('certificate',{}).get('gate_hits',0)>0:found={'gate_index':i,'witness':trial,'released':good,'restored':bad};break
    if found is None:return result(typ,'unknown',reason='individual_gate_activity_not_demonstrated',gate_index=i,releases=releases)
    releases.append(found)
   return result(typ,'valid',releases=releases)
  relaxed=dict(s,gates=[]);q=plan(relaxed,margin,seconds=max(0,seconds))
  if q['status']!='valid':return result(typ,'unknown',reason='released_motion_not_found')
  restored=route_check(s,q['answer'],.01);collision=restored.get('certificate',{}).get('gate_hits',0)>0
  return result(typ,'valid' if collision else 'unknown',release={'operation':'hold_all_gates_open','witness':q['answer'],'released_status':q['status'],'restored':restored})
 return result(typ,'unknown',reason='unsupported_public_condition')

def score_g(fixed,conditions,layout,answer=None,budget=DEFAULT_BUDGET):
 t=time.perf_counter();out={'version':VERSION,'status':'unknown','stages':{},'conditions':[],'uses_private_reference':False}
 try:s=assemble(fixed,layout)
 except (ValueError,KeyError,TypeError,IndexError) as e:return dict(out,status='format_error',reason=str(e))
 out['stages']['geometry']='valid'
 for b in bodies(s):
  for end in ['start','goal']:
   if not shape(s['free']).covers(E.footprint(b['vertices'],b[end])):return dict(out,status='violated',reason=end+'_collision')
 margin=next((c['clearance'] for c in conditions if c['type']=='complete_solution'),.35)
 # A GP route is a candidate witness. Its failure never alone invalidates layout.
 submitted=route_check(s,answer,margin) if answer is not None else None
 if submitted:out['submitted_route']=submitted
 if submitted and submitted['status']=='valid':full={'status':'valid','answer':answer,'certificate':submitted,'method':'submitted_GP_motion'}
 else:full=plan(s,margin,seconds=max(0,budget*.6))
 out['solution']=full;out['stages']['solvability']=full['status']
 for c in conditions:
  try:q=condition_check(s,c,full,margin,max(0,budget-(time.perf_counter()-t)))
  except Exception as e:q=result(c.get('type','unknown'),'evaluator_error',reason=type(e).__name__+':'+str(e))
  out['conditions'].append(q)
 states=[full['status']]+[z['status'] for z in out['conditions']]
 out['status']='violated' if 'violated' in states else 'evaluator_error' if 'evaluator_error' in states else 'format_error' if 'format_error' in states else 'valid' if all(z=='valid' for z in states) else 'unknown'
 if answer is not None:out['joint_status']='valid' if out['status']=='valid' and submitted['status']=='valid' else submitted['status'] if submitted['status']!='valid' else out['status']
 out['seconds']=time.perf_counter()-t;out['budget_seconds']=budget
 return out

