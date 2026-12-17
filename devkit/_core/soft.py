# SPDX-License-Identifier: Apache-2.0
"""Development SFS. Adaptive contact sampling and a one-body-width moving maximum."""
import collections, functools, itertools, math, sys
import numpy as np
import shapely as sp
from shapely.geometry import Polygon,Point,box,shape
from common import bodies as scene_bodies
M=.01
O=Point(0,0)
def dist(a,b):return math.hypot(a["x"]-b["x"], a["y"]-b["y"])
def arr(p):return np.asarray(p.exterior.coords[:-1],float)
def convex_parts(p):
    if p.geom_type!='Polygon':
        return [q for h in p.geoms for q in convex_parts(h)]
    if p.convex_hull.area-p.area < 1e-10:return [p.convex_hull]
    a=list(sp.get_parts(sp.constrained_delaunay_triangles(p)))
    # Merge adjacent triangles when their union is convex.
    while len(a)>1:
        g=sp.STRtree(a);ii,jj=g.query(a,predicate='touches')
        used=set();b=[]
        for i,j in zip(ii,jj):
            if i>=j or i in used or j in used:continue
            h=sp.convex_hull(sp.union(a[i],a[j]))
            if abs(h.area-(a[i].area+a[j].area))<1e-10:
                used.update((i,j));b.append(h)
        if not used:break
        a=[p for k,p in enumerate(a) if k not in used]+b
    return a
def minwidth(p):
    v=arr(p.convex_hull);edges=np.roll(v,1,axis=0)-v
    n=edges[:,::-1]*[1.,-1.];n/=np.linalg.norm(n,axis=1)[:,None]
    return float(np.ptp(v@n.T,axis=0).min())
def move(p,pose):
    a=math.radians(pose['theta_deg']);c=math.cos(a);s=math.sin(a)
    return p@np.array([[c,s],[-s,c]])+np.array([pose['x'],pose['y']])
def coords_diff(a,b):
    return (b[:,None,:]-a[None,:,:]).reshape(-1,2)
def hull(v):return sp.convex_hull(sp.multipoints(v))
def circle(n):
    a=np.arange(n)*2*math.pi/n
    return np.column_stack([np.cos(a),np.sin(a)])
NORM=circle(64)
def near0(p):
    return sp.distance(O,p.boundary) if p.contains(O) else 0.
def radius(verts):
    return max(math.hypot(*p) for p in verts)

def spatial(p):
    return {k:p[k] for k in ('x','y','theta_deg')}

def lerp(a,b,u):
    return {k:a[k]+(b[k]-a[k])*u for k in ('x','y','theta_deg')}

def interpolate(start,end,u):
    return {name:lerp(start[name],end[name],u) for name in start}

def travel(a,b,r):
    return dist(a,b)+r*math.radians(abs(b['theta_deg']-a['theta_deg']))


class Task:
    def __init__(self,scene):
        self.kind=scene['kind']
        self.timed=self.kind=='dynamic'
        self.bodies={b['id']:b['vertices'] for b in scene_bodies(scene)}
        self.free=shape(scene['free'])
        self.moving=[]
        self.shutters=[(shape(g['polygon']),g['open_intervals']) for g in scene['gates']]
        self.events=sorted({t for _,windows in self.shutters for x in windows for t in x})
        self.vmax=scene.get('limits',{}).get('linear_speed',0)
    def edges(self,a):
        if self.timed:
            for x,y in itertools.pairwise(a['frames']):yield x['poses'],y['poses'],x['t'],y['t']
        else:
            for j,(x,y) in enumerate(itertools.pairwise(a['poses'])):yield {'A':x},{'A':y},j,j+1
def tau(p):return (p['x'],p['y'],p['theta_deg'])
class Object:
    def __init__(self,name,p,still=True,exterior=False,gate=False):
        self.name=name;self.p=p
        self.is_gate=gate
        self.parts=[arr(c)for c in convex_parts(p)]
        self.width=minwidth(p) if not exterior else 1e6
        self.area=p.area;self.rad=radius(arr(p)) if not still else 0.
        self.vertices=arr(p)
        self.exterior=exterior;self.still=still
    def pose(self,a):
        if a is None:return self.p
        return Polygon(move(self.vertices,dict(zip(('x','y','theta_deg'),a))))
    def polys(self,a):
        if a is None:return self.parts
        p=dict(zip(('x','y','theta_deg'),a))
        return [move(c,p)for c in self.parts]

class Sliding:
    # Sweep the union of one-unit-wide rectangles of height h at each point of the contact profile.
    # Dominated samples are deleted. A stationary plateau longer than a width is filled explicitly.
    def __init__(self):
        self.queue=collections.deque();self.area=0.;self.x=0.
    def emit(self,x,h):
        if h<=0:return
        assert x>=self.x-1e-8
        q=self.queue
        while q and q[0][0]<=x:
            end,height=q.popleft()
            self.area+=max(0,end-self.x)*height;self.x=end
        if q:self.area+=max(0,x-self.x)*q[0][1]
        self.x=x
        while q and q[-1][1]<=h:q.pop()
        q.append((x+1,h))
    def total(self):
        s=self.area;last=self.x
        for end,h in self.queue:
            s+=max(0,end-last)*h;last=end
        return s

class Acc:
    def __init__(self):
        self.last=0.;self.tv=0.;self.d=0.;self.gap=0.;self.peak=0.;self.cover=0.;self.point=None
    def add(self,h,weight=0.):
        self.tv+=max(0.,h-self.last)
        self.d+=weight*(self.last+h)*.5
        self.peak=max(h,self.peak);self.last=h
class Eval:
    def __init__(self,i):
        self.t=t=Task(i)
        self.actors={k:Object(k,Polygon(v),False) for k,v in t.bodies.items()}
        self.obs=[Object('wall',box(-150,-150,180,180).difference(Polygon(t.free.exterior)),exterior=True)]
        for j,p in enumerate(t.free.interiors):self.obs.append(Object('hole'+str(j),Polygon(p)))
        self.sh=[Object('door'+str(j),p,gate=True)for j,(p,_)in enumerate(t.shutters)]
        self.moving=[Object('moving'+str(j),Polygon(g['body_vertices']),still=False,gate=True)for j,g in enumerate(t.moving)]
        self.ags=list(self.actors.values())
        self.body={q.name:q for q in self.ags+self.obs+self.sh+self.moving}
        assert len(self.body)==len(self.ags+self.obs+self.sh+self.moving)
        self.shapes=functools.lru_cache(6000)(lambda obj,pose:obj.pose(pose))
        self.local=functools.lru_cache(9000)(self._local)
    def _local(self,A,B,a,b,w):
        p,q=self.shapes(A,a),self.shapes(B,b)
        d=p.distance(q)
        if d>=M:return 0.,0.
        if d>0.:return min(1.,(M-d)/(.1*w)),0.
        frac=p.intersection(q).area/min(A.area,B.area)
        if frac>=1-1e-10:return 1.,1.
        valid=[];xpol=A.polys(a);ypol=B.polys(b)
        for v in xpol:
            for y in ypol:
                if np.any(y.max(axis=0)+.1*w+M<v.min(axis=0)) or np.any(v.max(axis=0)+.1*w+M<y.min(axis=0)):continue
                valid.append(hull(coords_diff(y,v)).buffer(M,quad_segs=16))
        union=sp.union_all(valid)
        z=near0(union)/(.1*w)
        return min(1.,max(z,frac)),frac
    def gates(self,h):
        return tuple(j for j,(p,wins) in enumerate(self.t.shutters)if not any((a<=h<=b if self.t.kind=='dynamic' else a<h<b)for a,b in wins))
    def run(self,ans,r,fine=1):
        t=self.t;acc=collections.defaultdict(Acc);npts=0;pos=collections.defaultdict(float);signals=collections.defaultdict(Sliding)
        def piece(no,left,right,x,y,g,u0,u1,exact=False):
            nonlocal npts
            if self.moving:
                left=left.copy();right=right.copy()
                for o,gate in zip(self.moving,t.moving):
                    left[o.name]=t.gate_pose(gate,x);right[o.name]=t.gate_pose(gate,y)
            q={k:tau(val)for k,val in left.items()};l={k:tau(val)for k,val in right.items()}
            delta={k:travel(left[k],right[k],self.body[k].rad)for k in q}
            obs=self.obs+self.sh+self.moving;inactive={o.name for j,o in enumerate(self.sh)if j not in g}
            pairs=itertools.chain(itertools.product(self.ags,obs),itertools.combinations(self.ags,2))
            active=set()
            for A,B in pairs:
                a,b=A.name,B.name;pair=B.name in self.actors;name=a+'|'+b
                w=A.width+(B.width if pair else 0.)
                tr=delta[a]+delta.get(b,0.)
                weight=max(tr,(y-x)*t.vmax if t.timed else 0.)/w
                origin=pos[name];pos[name]=origin+weight
                if b in inactive:continue
                def pose(k,u):
                    if k not in q:return None
                    if u==0 or not delta[k]:return q[k]
                    if u==1:return l[k]
                    return tuple(s+(e-s)*u for s,e in zip(q[k],l[k]))
                def at(u):
                    aa=pose(a,u);bb=pose(b,u)
                    return self.shapes(A,aa).distance(self.shapes(B,bb))
                if at(.5)>M+tr*.5+1e-9:continue
                active.add(name);e=acc[name]
                weight=max(tr,(y-x)*t.vmax if t.timed else 0.)/w
                step=min(.020,w/120.,B.width/12.,A.width/12.)/fine
                def record(u,ds):
                    nonlocal npts
                    aa=pose(a,u);bb=pose(b,u)
                    h,f=self.local(A,B,aa,bb,w);npts+=1
                    if f>e.cover:
                        e.cover=f;e.point={'edge':no,'u':u0+u*(u1-u0),'t':x+u*(y-x) if t.timed else None,'p':aa,'q':bb}
                    if h>0:
                        if tr<1e-10 and ds*weight>1.:
                            for j in range(1,int(math.ceil(ds*weight))):signals[name].emit(origin+(u-ds)*weight+j,h)
                        signals[name].emit(origin+u*weight,h)
                    e.add(h,ds*weight)
                def split(u,v):
                    mid=.5*(u+v)
                    if at(mid)>M+tr*(v-u)*.5+1e-9:
                        e.add(0.);return
                    if tr*(v-u)<=step or v-u<1e-9:
                        if tr>1e-10:record(mid,.5*(v-u));record(v,.5*(v-u))
                        else:record(v,v-u)
                        return
                    split(u,mid);split(mid,v)
                record(0.,0.)
                if not exact:split(0.,1.)
            for name,e in acc.items():
                if name not in active:e.add(0.)
        pk=r.get('peak') or {}
        for no,(a,b,start,end)in enumerate(t.edges(ans)):
            if end<=start:
                if end==start:
                    piece(no,a,b,start,end,self.gates(start),0.,1.)
                    continue
                raise ValueError('bad clock')
            cuts=set([start,end]+[h for h in t.events if start<h<end])
            if pk.get('edge')==no and 1e-12<pk['u']<1-1e-12:cuts.add(start+pk['u']*(end-start))
            for x,y in itertools.pairwise(sorted(cuts)):
                u=(x-start)/(end-start);v=(y-start)/(end-start)
                f=a if u==0 else interpolate(a,b,u);l=b if v==1 else interpolate(a,b,v)
                gates=self.gates((x+y)*.5)
                if gates!=self.gates(x):piece(no,f,f,x,x,self.gates(x),u,u,True)
                piece(no,f,l,x,y,gates,u,v)
                if gates!=self.gates(y):piece(no,l,l,y,y,self.gates(y),v,v,True)
        acc={k:e for k,e in acc.items()if e.peak>1e-10}
        F=max([e.cover for e in acc.values()]+[0.])
        H=max([e.peak for e in acc.values()]+[0.])

        # H already includes the maximum overlap fraction through _local.
        W=sum(z.total() for z in signals.values())
        return dict(SFS=min(99.,100.*(1.-H)*math.exp(-max(0.,W-H))),peak=H,window=W)
