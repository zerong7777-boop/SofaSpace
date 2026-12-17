# SPDX-License-Identifier: Apache-2.0
"""Additional *sufficient* GP certificates, with no task ID, fixture, or reference solution.
These checks apply to static connected two-hole instances.
The full public strip is checked in configuration space at the prescribed clearance.
"""
from math import radians,sin,cos,hypot,atan2,pi
from shapely.geometry import shape,Polygon,Point,LineString,box
from common import E,route_check
from planner import unwrap
from copy import deepcopy
import joint_predicates as t
def qbody(s,p):
 return E.footprint(s['body_vertices'],p)
def ok(g):
 return g['status']=='valid'
def parts(g):
 if hasattr(g,'geoms'):
  for p in g.geoms:yield from parts(p)
 else:yield g
def disk(s):
 # A disk contained in the body and connected to its origin by actual material.
 body=Polygon(s['body_vertices'])
 xs=sorted(set(x for x,y in s['body_vertices']))
 opts=[]
 for x,y in zip(xs,xs[1:]):
  u=(x+y)/2
  if body.contains(LineString([(0,0),(u,0)])) and body.contains(Point(u,0)):
   opts.append((Point(u,0).distance(body.boundary),u))
 if not opts:return None
 r,x=max(opts)
 return dict(cx=x,cy=0.,radius=r)
def gap_proof(s,c,d):
 f=shape(s['free']);w=s['world_size'];b=disk(s)
 if not b or f.geom_type!='Polygon' or len(f.interiors)!=2 or not f.is_valid:return
 R=b['radius']+d
 # Every point of an open gap shorter than 2R is within R of one of its boundary endpoints.
 # A disk fixed in the body would intersect a wall or miss the required clearance there.
 def center(p):return [p['x']+b['cx']*cos(radians(p['theta_deg'])),p['y']+b['cx']*sin(radians(p['theta_deg']))]
 p=center(s['start']);q=center(s['goal'])
 holes=sorted([Polygon(h) for h in f.interiors],key=lambda h:h.centroid.x)
 for axis in (0,1):
  idx=sorted({p[axis]for g in [f.exterior,*f.interiors]for p in g.coords})
  grid=[(l+h)/2 for l,h in zip(idx,idx[1:])if h>l+1e-5]
  if axis==0:grid=[c['transfer_x']]+grid
  for a in grid:
   ln=LineString([(a,0.),(a,w)]if axis==0 else [(0.,a),(w,a)])
   gg=[seg for seg in parts(f.intersection(ln)) if seg.geom_type=='LineString'and seg.length>1e-9]
   if len(gg)==1 and min(p[axis],q[axis])<a<max(p[axis],q[axis]) and gg[0].length<2*R-1e-6:
    return dict(kind='transfer_impossible',disk=b,axis=axis,at=a,center_start=p,center_goal=q,gap=list(gg[0].coords),width=gg[0].length,required=2*R)
 # Any rigidly attached material point has the same winding as the reference origin
 # around points in the hole or exterior. Join one hole to the exterior by a segment
 # that is entirely forbidden to the disk center. Its winding cannot change along it.
 for i,h in enumerate(holes):
  for axis in [1,0]:
   idx=sorted({p[axis] for g in [f.exterior,*f.interiors]for p in g.coords})
   for lo,hi in zip(idx,idx[1:]):
    if hi-lo<1e-6:continue
    a=(lo+hi)/2
    ln=LineString([(a,0),(a,w)]if axis==0 else [(0,a),(w,a)])
    for gap in parts(f.intersection(ln)):
     if gap.geom_type!='LineString' or not (1e-6<gap.length<2*R-1e-6):continue
     e0,e1=Point(gap.coords[0]),Point(gap.coords[-1])
     if e0.distance(h.boundary)>e1.distance(h.boundary):e0,e1=e1,e0
     if e0.distance(h.boundary)>1e-8 or e1.distance(f.exterior)>1e-8:continue
     return dict(kind='winding_impossible',disk=b,side=i,axis=axis,at=a,gap=[list(e0.coords[0]),list(e1.coords[0])],width=gap.length,required=2*R)
def winding(ps,h):
 o=h.representative_point();z=[(p['x']-o.x,p['y']-o.y)for p in ps]
 return sum(atan2(x*v-y*u,x*u+y*v)for (x,y),(u,v)in zip(z,z[1:]))/(2*pi)
def topology(s,c,d):
 # Retain the published strip, nominal centers, mandatory cuts, two single-hole cores and unique interface.
 f=shape(s['free']);w=s['world_size'];split=c['transfer_x'];floor=c['core_y_min'];cy=c['separator_y']
 if s['kind']!='static' or f.geom_type!='Polygon' or not f.is_valid or len(f.interiors)!=2:return
 holes=sorted([Polygon(h)for h in f.interiors],key=lambda h:h.centroid.x)
 cross=f.intersection(LineString([(split,0),(split,w)]))
 if cross.geom_type!='LineString' or cross.is_empty or cross.bounds[1]<floor:return
 v=s['body_vertices'];body=Polygon(v);L=min(-body.bounds[0],body.bounds[2])
 if L<=0 or not body.covers(LineString([(-L,0),(L,0)])):return
 rows=[]
 for i,oc in enumerate(c['orbits']):
  xl,xh=oc['strip_x'];cx,oy=oc['center'];a,b=[(0,split),(split,w)][i]
  core=f.intersection(box(a,floor,b,w))
  if core.geom_type!='Polygon' or len(core.interiors)!=1 or not holes[i].contains(Point(cx,oy)):return
  if not (a<xl<cx<xh<b):return
  if not Polygon(core.interiors[0]).equals(holes[i]):return
  if not t.core_cut_mandatory(f,s,cx)['must_cross_upper_cut']:return
  if not t.restricted_cut(s,floor,w,axis='x',at=cx,bands=((87,93),(267,273)))['excluded']:return
  # Strong additional condition. For any vertical-band pose with its origin in this
  # entire strip, the material centerline must stay in the widened x range. A
  # forbidden rectangle (contained in the prescribed margin around the hole)
  # keeps this segment on one side. Neither side has enough vertical extent.
  dx=L*sin(radians(3));left=xl-dx;right=xh+dx
  if not f.intersection(LineString([(left,floor),(right,floor)])).is_empty:return
  top=f.intersection(box(left,floor,right,w)).bounds[3]
  height=2*L*cos(radians(3))
  depth=max(cy-floor,top-cy)-height+.1
  depth=max(.2,depth)
  rect=box(left,cy-depth,right,cy+depth)
  if not holes[i].buffer(d-1e-6).covers(rect):return
  maxlen=max(cy-depth-floor,top-cy-depth)
  if maxlen>=height-1e-7:return
  rows.append(dict(side=i,at=cx,strip=[xl,xh],blocked_box=rect.bounds,top=top,floor=floor,axis_half=L,min_projection=height,max_space=maxlen,central_cut=True))
 return dict(interface=cross.bounds,cores=rows)
def get_loop(s,c,ps,side):
 holes=sorted([Polygon(h)for h in shape(s['free']).interiors],key=lambda h:h.centroid.x)
 for j in range(len(ps)):
  for k in range(j+3,len(ps)):
   a=ps[j];b=ps[k]
   if (a['x'],a['y'])!=(b['x'],b['y'])or (a['theta_deg']-b['theta_deg'])%360:continue
   seg=ps[j:k+1];poly=Polygon([(q['x'],q['y'])for q in seg])
   if not poly.is_valid or poly.area<1e-5 or poly.bounds[1]<c['core_y_min']:continue
   if (not side and poly.bounds[2]>c['transfer_x'])or(side and poly.bounds[0]<c['transfer_x']):continue
   if not poly.contains(holes[side]) or not poly.disjoint(holes[1-side]):continue
   w=winding(seg,holes[side]);other=winding(seg,holes[1-side])
   if abs(abs(w)-1)<1e-7 and abs(other)<1e-7:return dict(side=side,start=j,end=k,winding=round(w),other=round(other))
def prove_positive(s,c,d,submitted,known):
 geom=topology(s,c,d)
 if not geom:return
 hs=[submitted]
 if known and known!=submitted:hs.append(known)
 for source in hs:
  # Candidate generation solely to prove functional feasibility. Never change the judged submission.
  raw=source['poses'];cy=c['separator_y']
  for dr in (0.,.15,.10,.05,.20,.25,-.1):
   q=deepcopy(raw)
   if dr:
    for p in q[1:-1]:
     if p['y']>c['core_y_min'] and abs(p['y']-cy)>3:p['y']+=(-dr if p['y']>cy else dr)
   loops=[get_loop(s,c,q,i)for i in (0,1)]
   if not all(loops) or loops[0]['end']>loops[1]['start']:continue
   vv=route_check(s,dict(poses=q),d)
   if not ok(vv):continue
   # Also exhibit the frozen routine's winding convention (-1 left, +1 right).
   fixed=deepcopy(q)
   for z in loops:
    if z['winding']!=[-1,1][z['side']]:
     j=z['start'];k=z['end'];fixed[j:k+1]=fixed[j:k+1][::-1]
   fixed=unwrap(fixed)
   vf=route_check(s,dict(poses=fixed),d)
   if not ok(vf):continue
   loops2=[get_loop(s,c,fixed,i)for i in (0,1)]
   if not all(loops2) or [z['winding']for z in loops2]!=[-1,1]:continue
   return dict(kind='certified_two_loops',geometry=geom,source='submitted' if source is submitted else 'planner',offset=dr,poses=q,loops=loops,lb=vv['certificate']['lower_clearance'],signed_poses=fixed,signed_loops=loops2,signed_lb=vf['certificate']['lower_clearance'])

