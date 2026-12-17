# SPDX-License-Identifier: Apache-2.0
"""Offline walkthrough for two static SofaSpace training tasks.
Adapted from the v1.0.0 practice kit. The project demo reads unpacked JSON files.
This teaching script checks the two local contracts. It never uploads files.
"""
import math
from shapely.geometry import Polygon, box, shape
from shapely.affinity import rotate, translate

def require(ok,message):
    if not ok: raise ValueError(message)

def interp(a,b,t):
    return tuple(x+(y-x)*t for x,y in zip(a,b))

def triple(a):
    require(type(a) is dict and set(a)=={"x","y","theta_deg"},"expected x, y and theta_deg")
    c=tuple(a[k] for k in ("x","y","theta_deg"))
    require(all(type(x) in (int,float) and math.isfinite(x) for x in c),"expected finite numbers")
    return c

def body(poly,q):
    return translate(rotate(poly,q[2],origin=(0,0)),q[0],q[1])

def check(spec,submission):
    design=spec["task"]=="GP"
    require(type(submission) is dict,"expected a JSON object")
    if design:
        require(set(submission)=={"layout","answer"},"expected layout and answer")
        layout=submission["layout"]
        require(set(layout)=={"free","gates"} and layout["gates"]==[],"static layout needs free and an empty gates array")
        require(layout["free"]["type"] in ("Polygon","MultiPolygon"),"free must be polygonal")
        ans=submission["answer"]
    else:
        layout=spec["layout"]
        ans=submission
    require(set(ans)=={"poses"} and isinstance(ans["poses"],list),"expected poses array")
    require(2<=len(ans["poses"]) and (design or len(ans["poses"])<=64),"check pose count")
    free=shape(layout["free"])
    require(free.is_valid and not free.is_empty and not free.has_z and box(0,0,30,30).covers(free),"invalid free space")
    poly=Polygon(spec["vertices"])
    radius=max(math.hypot(x,y) for x,y in spec["vertices"])
    start,goal=map(triple,(spec["start"],spec["goal"]))
    route=list(map(triple,ans["poses"]))
    require(route[0]==start,"incorrect start")
    end=route[-1]
    require(end==goal if design else math.dist(end[:2],goal[:2])<=0.10 and abs((end[2]-goal[2]+180)%360-180)<=2,"incorrect goal")
    def gap(q):
        p=body(poly,q)
        return p.distance(free.boundary) if free.covers(p) else -1.
    if design:
        # A positive intersection is a concrete witness of a blocked direct route.
        if not any(body(poly,interp(start,goal,i/512)).difference(free).area>1e-10 for i in range(1,512)):
            return "INCONCLUSIVE | no direct obstruction witnessed"
    count=0
    def segment(a,b,depth=0):
        nonlocal count
        count+=1
        if count>30000: return 0
        m=interp(a,b,.5)
        d=gap(m)
        if d<spec["margin"]-1e-10: return -1
        # Every body point moves at most this much from the interval midpoint.
        limit=(math.dist(a[:2],b[:2])+radius*abs(math.radians(b[2]-a[2])))/2
        if d-limit>=spec["margin"]+1e-10: return 1
        if depth>=20: return 0
        l,r=segment(a,m,depth+1),segment(m,b,depth+1)
        return min(l,r)
    if any(gap(q)<spec["margin"]-1e-10 for q in route):
        return "FAIL | submitted pose violates clearance"
    for k,(a,b) in enumerate(zip(route,route[1:]),1):
        result=segment(a,b)
        if result<0: return f"FAIL | clearance violation on segment {k}"
        if result==0: return f"INCONCLUSIVE | segment {k} needs a tighter bound"
    return "PASS | full motion verified"+(" and direct motion blocked" if design else "")
