# SPDX-License-Identifier: Apache-2.0
import math,itertools
def dist(a,b):
    return math.hypot(a['x']-b['x'],a['y']-b['y'])
def angle(a,b):
    return abs((a['theta_deg']-b['theta_deg']+180)%360-180)
def cost(body,ps):
    radius=max(math.hypot(x,y) for x,y in body)
    return sum(dist(a,b)+radius*math.radians(abs(a['theta_deg']-b['theta_deg'])) for a,b in zip(ps,ps[1:]))
def length(s,a):
    if 'poses' in a:return cost(s['body_vertices'],a['poses'])
    if 'frames' in a:
        return sum(cost(b['vertices'],[f['poses'][b['id']] for f in a['frames']]) for b in s['bodies'])
    current=s['starts'].copy()
    total=0.
    for move in a.get('moves',a.get('actions')):
        name,ps=move['object'],move['poses']
        body=s['bodies'][name]
        if 'actions' in a:
            first,old=ps[0],current[name]
            total+=dist(old,first)+max(math.hypot(x,y) for x,y in body)*math.radians(angle(old,first))
        total+=cost(body,ps)
        current[name]=ps[-1]
    return total
