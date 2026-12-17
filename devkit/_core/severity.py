# SPDX-License-Identifier: Apache-2.0
"""Local SFS experiment. Collision sets are sets of correction vectors, not loss over frames."""
import os,sys,math,json,hashlib,collections,itertools,time,traceback,functools,heapq
from pathlib import Path
for e in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[e]='1'
import numpy as np, shapely as sp
from shapely.geometry import Polygon,Point,box
from shapely.ops import nearest_points
WD=Path(__file__).resolve().parent
import moving_tracks as P
from travelcost import *
M=.01;CAP=.20;TOL=.00038;O=Point(0,0)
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
def correction_group(pieces,size):
    # The union may be non-convex, so measure distance to the boundary of the whole forbidden set.
    if not pieces:return 0.,np.zeros(2),None
    union=pieces[0] if len(pieces)==1 else sp.union_all(pieces)
    if not union.contains(O):return 0.,np.zeros(2),union
    n=nearest_points(O,union.boundary)[1];v=np.array([n.x,n.y])
    return float(np.linalg.norm(v))/size,v,union
def joint(groups,width,inner=False):
    # Simultaneous corrections. Common case: a single active contact, with feasible proportional shifts.
    if not groups:return 0.,None
    lower=0.;worst=None;corr={};geo={};cause=None
    for (a,b),(polys,tags) in groups.items():
        if not polys:continue
        w=width[a]+(width[b] if b else 0.)
        x,u,region=correction_group(polys,w)
        geo[a,b]=region
        if x>lower:
            lower=x;worst=(a,b);cause='+'.join(sorted(set(t for t,p in zip(tags,polys) if p.contains(O))))
        if x>=CAP:return CAP,cause
        if x>0:
            corr[a]=corr.get(a,np.zeros(2))+u*width[a]/w
            if b:corr[b]=corr.get(b,np.zeros(2))-u*width[b]/w
    if lower<=1e-12 or len(width)==1:return lower,cause
    if max([np.linalg.norm(v)/width[k] for k,v in corr.items()]+[0])<=lower+1e-8 and all(not region.contains(Point(corr.get(a,np.zeros(2))-corr.get(b,np.zeros(2)))) or region.boundary.distance(Point(corr.get(a,np.zeros(2))-corr.get(b,np.zeros(2))))<1e-8 for (a,b),region in geo.items()):
        return lower,cause
    # More than one contact. Solve a disjunctive separating-plane problem only for active constraints.
    if getattr(joint,'dry',False):return (lower if inner else CAP),cause
    
    return milp_joint(groups,width,lower,inner),cause
def milp_joint(groups,width,lower,inner):
    from scipy.optimize import Bounds,milp,LinearConstraint
    import warnings
    names=list(width);n=len(names)
    var={k:2*j for j,k in enumerate(names)};K=2*n;cuts=[]
    def solve(cuts):
        rows=[];upper=[];N=K+1+sum(len(ns)for a,b,ns,hs in cuts)
        for j in range(n):
            block=np.zeros((len(NORM),N));block[:,2*j:2*j+2]=NORM
            block[:,K]=-(1. if inner else math.cos(math.pi/len(NORM)))
            rows.extend(block);upper.extend(np.zeros(len(NORM)))
        h=K+1
        for a,b,ns,hs in cuts:
            dim=len(ns);rowsum=np.zeros(N)
            for j,(normal,d) in enumerate(zip(ns,hs)):
                # active=1 => n . (delta_a - delta_b) >= d
                r=np.zeros(N);x=var[a];r[x:x+2]=-normal*width[a]
                if b:
                    x=var[b];r[x:x+2]=normal*width[b]
                big=max(1e-7,d+1.02*CAP*(width[a]+(width[b] if b else 0)))
                r[h+j]=big;rows.append(r);upper.append(big-d);rowsum[h+j]=-1
            rows.append(rowsum);upper.append(-1.);h+=dim
        obj=np.zeros(N);obj[K]=1
        lo=np.zeros(N);lo[:K]=-CAP*1.01;lo[K]=lower*math.cos(math.pi/len(NORM)) if inner else lower
        hi=np.ones(N);hi[:K]=CAP*1.01;hi[K]=CAP
        it=np.ones(N);it[:K+1]=0
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            res=milp(obj,integrality=it,bounds=Bounds(lo,hi),constraints=LinearConstraint(np.asarray(rows),-np.inf,np.asarray(upper)),options={'threads':1,'time_limit':3.,'mip_rel_gap':1e-6})
        if res.status==2:return None
        if res.status!=0:
            if res.status==1:return 'limit'
            raise RuntimeError('joint solver: '+res.message)
        return res.x
    present=set();sol=np.zeros(K+1)
    for rep in range(100):
        more=False
        for (a,b),(polys,tags) in groups.items():
            d=sol[var[a]:var[a]+2]*width[a]
            if b:d=d-sol[var[b]:var[b]+2]*width[b]
            for j,p in enumerate(polys):
                if (a,b,j) in present:continue
                q=Point(d)
                if not p.contains(q) or q.distance(p.boundary)<1e-9:continue
                # Inner subset / outer cover simplify the arc facets to keep the disjunction small.
                pp=p.simplify(.00075)
                if not inner:pp=pp.buffer(.000751,join_style='mitre')
                vertices=arr(sp.orient_polygons(pp));ed=np.roll(vertices,-1,axis=0)-vertices
                ns=ed[:,::-1]*[1.,-1.];ns/=np.maximum(1e-12,np.linalg.norm(ns,axis=1))[:,None]
                hs=(ns*vertices).sum(axis=1)
                keep=hs<=CAP*1.01*(width[a]+(width[b] if b else 0))
                if not keep.any():return CAP
                cuts.append((a,b,ns[keep],hs[keep]));present.add((a,b,j));more=True
        if not more:return min(CAP,max(lower,float(sol[K])))
        sol=solve(cuts)
        if isinstance(sol,str):return lower if inner else CAP
        if sol is None:return CAP
    raise RuntimeError('joint did not converge')
def physical(t,ans):
    now=0.
    for a,b,x,y in t.edges(ans):
        if not t.timed:continue
        if abs(x-now)>1e-8 or y<=x or y>t.deadline+1e-8:return 'clock'
        for k in a:
            if t.kind=='dynamic':
                if dist(a[k],b[k])>t.vmax*(y-x)+1e-7 or abs(a[k]['theta_deg']-b[k]['theta_deg'])>t.wmax*(y-x)+1e-7:return 'speed'
            elif dist(a[k],b[k])/(y-x)>t.vmax+1e-8 or abs(a[k]['theta_deg']-b[k]['theta_deg'])/(y-x)>t.wmax+1e-8:return 'speed'
        now=y
    return None
class Scene:
    def __init__(self,i):
        self.i=i;t=self.t=P.Task(i);self.body={};self.width={};self.count=0
        for k,v in t.bodies.items():
            p=Polygon(v);self.body[k]=[arr(b) for b in convex_parts(p)];self.width[k]=minwidth(p)
        self.wall=convex_parts(box(-150,-150,180,180).difference(t.free))
        self.tree=sp.STRtree(self.wall);self.wv=[arr(x)for x in self.wall]
        self.sh=[(arr(g),wins)for g,wins in t.shutters]
        self.mg=[(g,[arr(x) for x in convex_parts(Polygon(g['body_vertices']))],P.radius(g['body_vertices']))for g in t.moving]
        self.cache={};self.K=list(t.bodies);self.pairs=list(itertools.combinations(self.K,2))
    def gates(self,h):
        if self.t.kind=='dynamic':return tuple(j for j,(g,wins)in enumerate(self.sh)if not any(a<=h<=b for a,b in wins))
        return tuple(j for j,(g,wins)in enumerate(self.sh)if not any(a<h<b for a,b in wins))
    def sweep(self,k,a,b):
        p=(k,a['x'],a['y'],a['theta_deg'],b['x'],b['y'],b['theta_deg'])
        if p in self.cache:return self.cache[p]
        u=[move(v,a) for v in self.body[k]];v=[move(vv,b) for vv in self.body[k]] if a!=b else u
        r=self.t.radii[k]*math.radians(a['theta_deg']-b['theta_deg'])**2/8.
        o=[(x,y,hull(np.vstack((x,y))))for x,y in zip(u,v)]
        x=(o,r)
        if len(self.cache)<5000:self.cache[p]=x
        return x
    def severity(self,left,right,x,y,gates,point):
        # Point: inscribed circular clearance buffers bound from below. Interval: circumscribed from above.
        self.count+=1;t=self.t
        group=collections.defaultdict(lambda:([],[]))
        B={k:self.sweep(k,left[k],right[k]) for k in self.K}
        active=set();required={}
        # The whole swept polygon is contained in the hull of endpoint polygons plus R * (dtheta)^2/8.
        # Joint relative sweeps use synchronized endpoint differences, with both angular error terms.
        def add(a,b,q0,q1,p0,p1,e,tag):
            h=coords_diff(q0,p0)
            if not point:h=np.vstack((h,coords_diff(q1,p1)))
            raw=hull(h)
            margin=M+e
            if not point:margin/=math.cos(math.pi/(4*16))
            pol=raw.buffer(margin,quad_segs=16)
            if pol.contains(O):
                if pol.boundary.distance(O)>=(self.width[a]+(self.width[b] if b else 0))*CAP:return True
                active.add(a)
                if b:active.add(b)
            group[a,b][0].append(pol);group[a,b][1].append(tag)
            return False
        dyn=[]
        for g,vs,r in self.mg:
            p=t.gate_pose(g,x);q=t.gate_pose(g,y)
            err=r*math.radians(q['theta_deg']-p['theta_deg'])**2/8
            for v in vs:
                a=move(v,p);b=move(v,q);dyn.append((a,b,hull(np.vstack((a,b))),err))
        for j in gates:
            a=self.sh[j][0];dyn.append((a,a,Polygon(a),0.))
        # Fast no-contact certificate, and broad phase for all constraints that can influence correction.
        pending=[]
        for k in self.K:
            parts,err=B[k];rad=self.width[k]*CAP+M+err+.0001
            for a,b,h in parts:
                for idx in self.tree.query(h,predicate='dwithin',distance=rad):
                    ob=self.wall[idx];v=self.wv[idx]
                    if h.distance(ob)>M+err+.0001:pending.append((k,None,a,b,v,v,err,'wall'))
                    elif add(k,None,a,b,v,v,err,'wall'):return CAP,'wall'
                for c,d,w,erg in dyn:
                    dis=w.distance(h)
                    if dis>rad+erg:continue
                    if dis>M+err+erg+.0001:pending.append((k,None,a,b,c,d,err+erg,'gate'))
                    elif add(k,None,a,b,c,d,err+erg,'gate'):return CAP,'gate'
        for k,l in self.pairs:
            parts,e1=B[k];other,e2=B[l];err=e1+e2;rad=(self.width[k]+self.width[l])*CAP+M+err+.0001
            for a,b,h in parts:
                for c,d,w in other:
                    dis=h.distance(w)
                    if dis>rad:continue
                    if dis>M+err+.0001:pending.append((k,l,a,b,c,d,err,'pair'))
                    elif add(k,l,a,b,c,d,err,'pair'):return CAP,'pair'
        if not active:return 0.,None
        # Propagate contacts to stationary neighbors which may themselves have to move.
        while True:
            size=len(active)
            for a,b,*_ in pending:
                if b and (a in active or b in active):active.update((a,b))
            for a,b in group:
                if b and (a in active or b in active):active.update((a,b))
            if size==len(active):break
        for rec in pending:
            if rec[0] in active:add(*rec)
        return joint({k:v for k,v in group.items() if k[0] in active},{k:self.width[k] for k in sorted(active)},point)
    def route(self,ans,tol=TOL):
        t=self.t;self.cache={};self.count=0
        # One-sided limits at opening and closing events, plus the instantaneous gate state.
        pieces=[];points=[]
        for no,(a,b,start,end) in enumerate(t.edges(ans)):
            cuts=sorted(set([start,end]+[h for h in t.events if start<h<end]))
            for x,y in itertools.pairwise(cuts):
                u=(x-start)/(end-start);v=(y-start)/(end-start)
                f=a if u==0 else P.interpolate(a,b,u);l=b if v==1 else P.interpolate(a,b,v)
                gates=self.gates((x+y)*.5)
                pieces.append((no,f,l,x,y,gates,u,v))
                if self.gates(x)!=gates:points.append((no,f,x,self.gates(x),u))
                if self.gates(y)!=gates:points.append((no,l,y,self.gates(y),v))
        best=0.;arg={};cache={};upper=0.;boxes=[];stop=0
        def record(no,q,h,g,u):
            nonlocal best,arg
            key=(tuple((k,p['x'],p['y'],p['theta_deg'])for k,p in q.items()),h if self.mg else 0,g)
            if key not in cache:cache[key]=self.severity(q,q,h,h,g,True)
            r,tag=cache[key]
            if r>best:
                best=r;arg=dict(edge=no,u=u,t=h if t.timed else None,tag=tag,pose={k:[p['x'],p['y'],p['theta_deg']]for k,p in q.items()},closed=list(g))
            return r
        joint.dry=True
        if len(t.bodies)>1:
            for no,a,b,x,y,g,u,v in pieces:
                for u0 in (0.,1.,.50,.25,.75):
                    if best>=CAP:break
                    record(no,P.interpolate(a,b,u0),x+(y-x)*u0,g,u+(v-u)*u0)
            cache.clear()
        joint.dry=False
        for no,q,h,g,u in points:
            record(no,q,h,g,u)
            if best>=CAP:break
        for no,a,b,x,y,g,u,v in pieces:
            if best>=CAP:break
            record(no,a,x,g,u);record(no,b,y,g,v)
            if best<CAP:record(no,P.interpolate(a,b,.5),(x+y)/2,g,(u+v)*.5)
        def refine(z,depth):
            nonlocal best,upper,stop
            if best>=CAP:return
            no,a,b,x,y,g,u,v=z
            if depth:
                record(no,P.interpolate(a,b,.5),(x+y)*.5,g,(u+v)*.5)
                if best>=CAP:return
            hi,tag=self.severity(a,b,x,y,g,False)
            if hi<=best+tol or depth>=15 or self.count>3500 or (len(t.bodies)>1 and depth>=10 and hi-best<.0025):
                upper=max(upper,hi)
                if hi>best+tol:stop+=1
                return
            c=P.interpolate(a,b,.5);h=(x+y)*.5;s=(u+v)*.5
            refine((no,a,c,x,h,g,u,s),depth+1);refine((no,c,b,h,y,g,s,v),depth+1)
        for z in pieces:
            if best>=CAP:break
            refine(z,0)
        return dict(lo=best,hi=max(best,upper),peak=arg,calls=self.count,stops=stop)
def score(v,tau=.1):return max(0.,1-v/tau)
