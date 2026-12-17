# SPDX-License-Identifier: Apache-2.0
import sys,json,math,shapely,itertools
from shapely.geometry import shape,box,Polygon
from travelcost import *
import numpy as np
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
    def __init__(self,i):
        self.id=i
        s=i['scene']
        self.s=s
        self.kind=s['kind']
        self.key=i['key']
        self.timed=self.kind in ('time_multi','time_windows','dynamic','multi_dynamic')
        if self.key=='frames':
            self.bodies={b['id']:b['vertices'] for b in s['bodies']}
            self.starts={b['id']:b['start'] for b in s['bodies']}
            self.goals={b['id']:b['goal'] for b in s['bodies']}
        elif self.key=='poses':
            self.bodies={'T':s['body_vertices']}
            self.starts={'T':s['start']}
            self.goals={'T':s['goal']}
        else:
            self.bodies=s['bodies']
            self.starts=s['starts']
            self.goals=s.get('terminal_goals',{s.get('target_key','T'):s['goal']})
        self.radii={k:radius(v) for k,v in self.bodies.items()}
        self.initial=self.distance(self.starts)
        assert self.initial>0
        self.free=shape(s['free'])
        limits=s.get('limits',{})
        self.vmax=limits.get('linear_speed',s.get('vmax',1.5))
        self.wmax=limits.get('angular_speed',s.get('wmax',90.))
        self.deadline=limits.get('deadline',s.get('deadline',float('inf')))
        self.shutters=[]
        self.moving=[]
        self.events=set()
        for g in s.get('gates',[]):
            if 'motion' in g:
                self.moving.append(g)
                self.events.update(row[0] for row in g['motion'])
            elif 'polygon' in g:
                self.shutters.append((shape(g['polygon']),g['open_intervals']))
            else:
                self.shutters.append((box(*g['bounds']),g['windows'] if 'windows' in g else [g['open']]))
        for _,windows in self.shutters:
            for pair in windows:self.events.update(pair)

    def distance(self,state):
        return sum(dist(state[k],g)+self.radii[k]*math.radians(angle(state[k],g)) for k,g in self.goals.items())

    def direct(self):
        goals={}
        for k,g in self.goals.items():
            p=self.starts[k]
            goals[k]=dict(g,theta_deg=p['theta_deg']+((g['theta_deg']-p['theta_deg']+180)%360-180))
        def duration(k):
            return max(dist(self.starts[k],goals[k])/self.vmax,angle(self.starts[k],goals[k])/self.wmax)
        if self.key=='frames':
            return {'frames':[{'t':0,'poses':self.starts},{'t':max(duration(k) for k in goals),'poses':goals}]}
        moves=[]
        now=0.
        for k,g in goals.items():
            p=self.starts[k]
            if not dist(p,g) and not angle(p,g):continue
            ps=[p,g]
            if self.timed:
                ps=[dict(p,t=now),dict(g,t=now+duration(k))]
                now=ps[-1]['t']
            if self.key=='poses':return {'poses':ps}
            moves.append({'object':k,'poses':ps})
        return {self.key:moves}

    def edges(self,answer):
        if self.key=='frames':
            for a,b in itertools.pairwise(answer['frames']):
                yield a['poses'],b['poses'],a['t'],b['t']
            return
        state=self.starts.copy()
        moves=[dict(object='T',poses=answer['poses'])] if self.key=='poses' else answer[self.key]
        for m in moves:
            ps=m['poses']
            k=m['object']
            if self.key=='actions':
                first=ps[0]['theta_deg']
                orig=state[k]['theta_deg']
                ps=[dict(state[k],theta_deg=first+((orig-first+180)%360-180))]+ps
            for a,b in itertools.pairwise(ps):
                left,right=state.copy(),state.copy()
                left[k],right[k]=spatial(a),spatial(b)
                yield left,right,a.get('t',0.),b.get('t',1.)
            state[k]=spatial(ps[-1])

    def gate_pose(self,g,t):
        motion=np.asarray(g['motion'],float)
        x,y,th=(float(np.interp(t,motion[:,0],motion[:,z])) for z in (1,2,3))
        return dict(x=x,y=y,theta_deg=th)

    def closed(self,t):
        for p,wins in self.shutters:
            if self.kind=='dynamic':
                opened=any(a<=t<=b for a,b in wins)
            else:
                opened=any(a<t<b for a,b in wins)
            if not opened:yield p

