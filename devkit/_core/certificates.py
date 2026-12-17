# SPDX-License-Identifier: Apache-2.0
"""Candidate-world certificates; never inherit the training generator's floor."""
from common import *
from shapely import affinity

def interior_material(v,spacing=.35):
 poly=Polygon(v);x0,y0,x1,y1=poly.bounds
 return [[float(x),float(y)] for x in np.arange(x0+spacing/2,x1,spacing) for y in np.arange(y0+spacing/2,y1,spacing) if poly.covers(Point(x,y))]

def connected(geometry,a,b):
 parts=list(geometry.geoms) if hasattr(geometry,'geoms') else [geometry]
 starts=[i for i,g in enumerate(parts) if g.covers(Point(*a))];targets={i for i,g in enumerate(parts) if g.covers(Point(*b))};seen=set(starts);stack=starts[:]
 while stack:
  i=stack.pop()
  if i in targets:return True
  for j,g in enumerate(parts):
   if j not in seen and parts[i].intersects(g):seen.add(j);stack.append(j)
 return False

def heading_band_superset(s,theta,half_band=3):
 v=s['body_vertices'];radius=max(math.hypot(*z) for z in v);w=s['world_size']
 expanded=shape(s['free']).buffer((radius*math.radians(half_band)+1e-6)/math.cos(math.pi/64),quad_segs=16)
 c=math.cos(math.radians(theta));sn=math.sin(math.radians(theta))
 pad=0 if Polygon(v).covers(Point(0,0)) else radius
 out=box(-pad,-pad,w+pad,w+pad)
 material=v+[[.5*(a[0]+b[0]),.5*(a[1]+b[1])] for a,b in zip(v,v[1:]+v[:1])]
 for a,b in zip(v,v[1:]+v[:1]):
  n=max(1,math.ceil(math.hypot(b[0]-a[0],b[1]-a[1])/.25))
  material += [[a[0]+(b[0]-a[0])*j/n,a[1]+(b[1]-a[1])*j/n] for j in range(1,n)]
 material += interior_material(v,.5)
 for x,y in material:out=out.intersection(affinity.translate(expanded,-c*x+sn*y,-sn*x-c*y))
 return out

def cover_cut(s,axis,at,angles,tol=.025,max_cells=30000):
 free=shape(s['free']);v=s['body_vertices'];radius=max(math.hypot(*p) for p in v);w=s['world_size']
 vs=v+[[.5*(a[0]+b[0]),.5*(a[1]+b[1])] for a,b in zip(v,v[1:]+v[:1])]
 # Thin walls can cut the interior of a long edge while missing its two
 # vertices and midpoint. Additional boundary material samples strengthen the
 # sufficient certificate without changing geometry or admissible clearance.
 for a,b in zip(v,v[1:]+v[:1]):
  n=max(1,math.ceil(math.hypot(b[0]-a[0],b[1]-a[1])/.18))
  vs += [[a[0]+(b[0]-a[0])*j/n,a[1]+(b[1]-a[1])*j/n] for j in range(1,n)]
 # A thin obstacle can be wholly inside the rigid body, missing every sampled
 # boundary point. Interior material points remain valid necessary constraints.
 vs += interior_material(v)
 material_origin=Polygon(v).covers(Point(0,0))
 if material_origin:vs+=[[0,0]]
 pad=0 if material_origin else radius
 stack=[(-pad,w+pad,lo,hi) for lo,hi in angles];count=0;unknown=[]
 while stack:
  lo,hi,a,b=stack.pop();count+=1;mid=(lo+hi)/2;theta=(a+b)/2
  px,py=(at,mid) if axis=='x' else (mid,at);bound=(hi-lo)/2+radius*math.radians(b-a)/2
  ca=math.cos(math.radians(theta));sa=math.sin(math.radians(theta));hit=False
  for x,y in vs:
   pt=Point(px+ca*x-sa*y,py+sa*x+ca*y)
   if not free.covers(pt) and pt.distance(free)>bound+1e-8:hit=True;break
  if hit:continue
  if count>=max_cells or (hi-lo<tol and radius*math.radians(b-a)<tol):unknown.append([lo,hi,a,b]);continue
  if hi-lo>=radius*math.radians(b-a):stack.extend([(lo,mid,a,b),(mid,hi,a,b)])
  else:stack.extend([(lo,hi,a,theta),(lo,hi,theta,b)])
 return dict(excluded=not unknown,cells=count,unknown_count=len(unknown),unknown_examples=unknown[:3],axis=axis,at=at,angles=angles,world_size=w,method='material-point Lipschitz cover on the submitted world; unresolved cells are unknown')
