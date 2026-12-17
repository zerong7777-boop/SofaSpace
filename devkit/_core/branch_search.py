# SPDX-License-Identifier: Apache-2.0
"""Public candidate geometry and clocks only. Requires the frozen base verifier."""
from common import *
import time,math
from copy import deepcopy
from shapely.ops import unary_union
from shapely.geometry import LineString
from planner import plan_static,plan as oldplan,timed,unwrap

def combine_tracks(s, tracks):
    times = sorted({0.0, *[f['t'] for tr in tracks.values() for f in tr]})

    def at(tr, t):
        if t <= tr[0]['t']:
            return dict(tr[0]['pose'])
        for a, b in zip(tr, tr[1:]):
            if t <= b['t']:
                return {k: a['pose'][k] + (b['pose'][k] - a['pose'][k]) * (t - a['t']) / (b['t'] - a['t']) for k in ['x', 'y', 'theta_deg']}
        return dict(tr[-1]['pose'])
    out = [dict(t=t, poses={bid: at(tr, t) for bid, tr in tracks.items()}) for t in times]
    for b in s['bodies']:
        out[0]['poses'][b['id']] = deepcopy(b['start'])
        out[-1]['poses'][b['id']] = deepcopy(b['goal'])
    return out

def parking_plan(s, margin=0.35, seconds=90):
    if seconds <= 0:
        return dict(status='unknown', reason='public_parking_nonpositive_budget')
    if s['kind'] == 'static' or s.get('gates') or len(bodies(s)) != 2:
        return oldplan(s, margin, seconds)
    started = time.perf_counter()
    bs = bodies(s)
    w = s['world_size']
    free = shape(s['free'])
    endpoints = [Point(b[k]['x'], b[k]['y']) for b in bs for k in ['start', 'goal']]
    mainline = unary_union(endpoints).convex_hull.buffer(max(2, margin + max((max((abs(y) for x, y in b['vertices'])) for b in bs))))
    side = free.difference(mainline)
    components = [side] if side.geom_type == 'Polygon' else [g for g in side.geoms if g.geom_type == 'Polygon']
    spots = []
    for poly in sorted(components, key=lambda g: -g.area):
        if poly.area < 4:
            continue
        spots += [poly.representative_point(), poly.centroid]
        x0, y0, x1, y1 = poly.bounds
        spots += [Point(x0 + (x1 - x0) * u, y0 + (y1 - y0) * v) for u in [0.25, 0.5, 0.75] for v in [0.4, 0.65, 0.85]]
    for bi in [1, 0]:
        parked = bs[bi]
        other = bs[1 - bi]
        for spot in spots:
            for angle in [parked['start']['theta_deg'], 90, 180, 270]:
                if time.perf_counter() - started > seconds:
                    return dict(status='unknown', reason='public_parking_budget')
                pp = dict(x=spot.x, y=spot.y, theta_deg=angle)
                foot = E.footprint(parked['vertices'], pp)
                if not free.buffer(-margin - 0.03).covers(foot):
                    continue
                if foot.distance(E.footprint(other['vertices'], other['start'])) < margin + 0.03 or foot.distance(E.footprint(other['vertices'], other['goal'])) < margin + 0.03:
                    continue
                current = {b['id']: b['start'] for b in bs}
                tracks = {b['id']: [dict(t=0, pose=b['start'])] for b in bs}
                now = 0
                good = True
                solutions = []
                for body, end in [(parked, pp), (other, other['goal']), (parked, parked['goal'])]:
                    blocked = unary_union([E.footprint(b['vertices'], current[b['id']]) for b in bs if b['id'] != body['id']])
                    sc = dict(kind='static', world_size=w, free=mapping(free.difference(blocked)), body_vertices=body['vertices'], start=current[body['id']], goal=end)
                    remain = seconds - (time.perf_counter() - started)
                    if remain <= 0:
                        return dict(status='unknown', reason='public_parking_budget_before_leg')
                    q = plan_static(sc, margin, seconds=min(8, remain), step=0.5)
                    if time.perf_counter() - started >= seconds:
                        return dict(status='unknown', reason='public_parking_budget_after_leg')
                    if q['status'] != 'valid':
                        good = False
                        break
                    tr = timed(q['answer']['poses'], s['limits']['linear_speed'], s['limits']['angular_speed'], now)
                    tracks[body['id']] += tr if now else tr[1:]
                    now = tr[-1]['t'] + 0.1
                    current[body['id']] = end
                    solutions.append(q['certificate'])
                if not good:
                    continue
                if time.perf_counter() - started >= seconds:
                    return dict(status='unknown', reason='public_parking_budget_before_final_replay')
                answer = dict(frames=combine_tracks(s, tracks))
                cert = route_check(s, answer, margin)
                if time.perf_counter() - started >= seconds:
                    return dict(status='unknown', reason='public_parking_budget_after_final_replay')
                if cert['status'] == 'valid':
                    return dict(status='valid', answer=answer, certificate=cert, seconds=time.perf_counter() - started, method='public geometry temporary parking with three continuously certified subpaths and final full simultaneous replay', public_parking_pose=pp, parked_body=parked['id'], subpath_certificates=solutions)
    remain = seconds - (time.perf_counter() - started)
    if remain <= 1:
        return dict(status='unknown', reason='public_parking_search_exhausted')
    result = oldplan(s, margin, remain)
    if time.perf_counter() - started >= seconds:
        return dict(status='unknown', reason='public_parking_budget_after_fallback')
    return result

def plan_section(s, margin=0.35, seconds=45, step=0.4):
    begin = time.perf_counter()
    free = shape(s['free'])
    w = s['world_size']
    a = s['start']
    g = s['goal']
    axis = 'y' if abs(a['y'] - g['y']) > abs(a['x'] - g['x']) else 'x'
    at = (a[axis] + g[axis]) / 2
    section = free.intersection(LineString([(0, at), (w, at)] if axis == 'y' else [(at, 0), (at, w)]))
    parts = list(section.geoms) if hasattr(section, 'geoms') else [section]
    for part in sorted(parts, key=lambda q: -q.length):
        if part.length < 2 * margin:
            continue
        point = part.interpolate(0.5, normalized=True)
        for angle in dict.fromkeys([a['theta_deg'], g['theta_deg'], 0, 90]):
            remain = seconds - (time.perf_counter() - begin)
            if remain <= 0:
                return dict(status='unknown', reason='section_staging_budget')
            middle = dict(x=point.x, y=point.y, theta_deg=angle)
            if not free.buffer(-margin - 0.02).covers(E.footprint(s['body_vertices'], middle)):
                continue
            first = plan_static(dict(s, goal=middle), margin, seconds=min(15, remain), step=step)
            remain = seconds - (time.perf_counter() - begin)
            if first['status'] != 'valid' or remain <= 0:
                continue
            second = plan_static(dict(s, start=middle), margin, seconds=min(15, remain), step=step)
            if second['status'] != 'valid':
                continue
            answer = dict(poses=unwrap(first['answer']['poses'] + second['answer']['poses'][1:]))
            q = route_check(s, answer, margin)
            if time.perf_counter() - begin >= seconds:
                return dict(status='unknown', reason='section_staging_budget_after_replay')
            if q['status'] == 'valid':
                return dict(status='valid', answer=answer, certificate=q, method='Public midpoint free-section staging with two independently certified SE2 routes and final continuous replay.')
    remain = seconds - (time.perf_counter() - begin)
    return plan_static(s, margin, seconds=remain, step=step) if remain > 0 else dict(status='unknown', reason='section_staging_exhausted')

def branch_plan(s, margin=0.35, seconds=90):
    if s['kind'] == 'static' or len(bodies(s)) != 1:
        return oldplan(s, margin, seconds)
    begin = time.perf_counter()
    f = shape(s['free'])
    w = s['world_size']
    mid = (bodies(s)[0]['start']['y'] + bodies(s)[0]['goal']['y']) / 2
    for domain in [box(0, 0, w, mid), box(0, mid, w, w)]:
        remain = seconds - (time.perf_counter() - begin)
        if remain <= 0:
            return dict(status='unknown', reason='branch_candidate_budget')
        clipped = f.intersection(domain)
        if not all((clipped.covers(E.footprint(bodies(s)[0]['vertices'], bodies(s)[0][k])) for k in ['start', 'goal'])):
            if f.geom_type != 'Polygon' or not f.interiors:
                continue
            hole = max([Polygon(h) for h in f.interiors], key=lambda h: h.area)
            x0, _, x1, _ = hole.bounds
            clipped = f.intersection(domain.union(box(0, 0, x0, w)).union(box(x1, 0, w, w)))
        q = oldplan(dict(s, free=mapping(clipped)), margin, min(35, remain))
        if q['status'] == 'valid':
            replay = route_check(s, q['answer'], margin)
            if replay['status'] == 'valid':
                return dict(q, certificate=replay, method='Candidate-only lower/upper free-space branches and final full-scene replay')
    remain = seconds - (time.perf_counter() - begin)
    return oldplan(s, margin, remain) if remain > 0 else dict(status='unknown', reason='branch_search_exhausted')

def public_plan(s,margin=.35,seconds=90):
    if seconds<=0:return dict(status='unknown',reason='nonpositive_public_search_budget')
    if s['kind']=='static':return oldplan(s,margin,seconds)
    if len(bodies(s))==2 and not s.get('gates'):return parking_plan(s,margin,seconds)
    if len(bodies(s))==1:return branch_plan(s,margin,seconds)
    return oldplan(s,margin,seconds)
