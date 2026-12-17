# SPDX-License-Identifier: Apache-2.0
"""Candidate-only search extension; load frozen base common/planner first."""
from common import *
import time,math
from copy import deepcopy
from shapely.ops import unary_union
from planner import plan_static,plan as oldplan,timed,schedule_one,gate_staging_candidates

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

def public_plan(s, margin=0.35, seconds=90):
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
                    q = plan_static(sc, margin, seconds=min(8, remain), step=0.5)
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
                answer = dict(frames=combine_tracks(s, tracks))
                cert = route_check(s, answer, margin)
                if cert['status'] == 'valid':
                    return dict(status='valid', answer=answer, certificate=cert, seconds=time.perf_counter() - started, method='public geometry temporary parking with three continuously certified subpaths and final full simultaneous replay', public_parking_pose=pp, parked_body=parked['id'], subpath_certificates=solutions)
    remain = seconds - (time.perf_counter() - started)
    return oldplan(s, margin, remain) if remain > 1 else dict(status='unknown', reason='public_parking_search_exhausted')

def public_plan_timed(s, margin=0.35, seconds=120):
    if s['kind'] == 'static' or len(bodies(s)) != 2 or (not s.get('gates')):
        return public_plan(s, margin, seconds)
    begin = time.perf_counter()
    bs = bodies(s)
    free = shape(s['free'])
    w = s['world_size']
    remaining = lambda: seconds - (time.perf_counter() - begin)
    closed = free.difference(unary_union([shape(g['polygon']) for g in s['gates']]))
    comps = [closed] if closed.geom_type == 'Polygon' else [q for q in closed.geoms if q.geom_type == 'Polygon']

    def step(state, b, end):
        current, tracks, now = deepcopy(state)
        if remaining() <= 0:
            return None
        obstacle = unary_union([E.footprint(q['vertices'], current[q['id']]) for q in bs if q['id'] != b['id']])
        sc = dict(kind='static', world_size=w, free=mapping(free.difference(obstacle)), body_vertices=b['vertices'], start=current[b['id']], goal=end)
        q = plan_static(sc, margin, seconds=min(7, remaining()), step=0.5)
        if q['status'] != 'valid' or remaining() <= 0:
            return None
        legbody = dict(b, start=current[b['id']], goal=end)
        tr = schedule_one(s, legbody, q['answer']['poses'], now, margin)
        if not tr:
            if remaining() <= 0:
                return None
            for candidate in gate_staging_candidates(sc, s, legbody, margin, min(10, remaining())):
                if remaining() <= 0:
                    return None
                tr = schedule_one(s, legbody, candidate, now, margin)
                if tr:
                    break
        if not tr or remaining() <= 0:
            return None
        tracks[b['id']] += tr if tr[0]['t'] > tracks[b['id']][-1]['t'] else tr[1:]
        current[b['id']] = end
        return (current, tracks, tr[-1]['t'] + 0.1)
    for bi in sorted(range(2), key=lambda j: bs[j]['start'] != bs[j]['goal']):
        parked, other = (bs[bi], bs[1 - bi])
        spots = []
        for poly in sorted(comps, key=lambda q: -q.area):
            x0, y0, x1, y1 = poly.bounds
            spots.extend([poly.centroid, poly.representative_point()])
            spots.extend((Point(x0 + (x1 - x0) * u, y0 + (y1 - y0) * v) for u in [0.7, 0.3, 0.5, 0.85, 0.15] for v in [0.2, 0.8, 0.5]))
        for spot in spots:
            for angle in dict.fromkeys([parked['start']['theta_deg'], 90]):
                if remaining() <= 0:
                    return dict(status='unknown', reason='public_timed_parking_budget')
                pp = dict(x=spot.x, y=spot.y, theta_deg=angle)
                fp = E.footprint(parked['vertices'], pp)
                if not free.buffer(-margin - 0.025).covers(fp):
                    continue
                if any((fp.distance(E.footprint(other['vertices'], other[k])) < margin + 0.025 for k in ['start', 'goal'])):
                    continue
                if any((fp.distance(shape(g['polygon'])) < margin + 0.025 for g in s['gates'])):
                    continue
                state = step(({b['id']: b['start'] for b in bs}, {b['id']: [dict(t=0, pose=b['start'])] for b in bs}, 0), parked, pp)
                if state is None:
                    continue
                stages = []
                origin = E.footprint(other['vertices'], dict(x=0, y=0, theta_deg=other['goal']['theta_deg']))
                _, body_y0, _, body_y1 = origin.bounds
                for gate in sorted(s['gates'], key=lambda g: shape(g['polygon']).distance(Point(other['goal']['x'], other['goal']['y']))):
                    gb = shape(gate['polygon']).bounds
                    for yy in [gb[1] - body_y1 - margin - 0.5, gb[3] - body_y0 + margin + 0.5]:
                        sp = dict(other['goal'], y=yy)
                        sf = E.footprint(other['vertices'], sp)
                        if not free.buffer(-margin - 0.025).covers(sf):
                            continue
                        if sf.distance(fp) < margin + 0.025 or sf.distance(E.footprint(parked['vertices'], parked['goal'])) < margin + 0.025:
                            continue
                        if any((sf.distance(shape(g['polygon'])) < margin + 0.025 for g in s['gates'])):
                            continue
                        stages.append(sp)
                stages.append(other['goal'])
                for poly in comps:
                    if not poly.covers(Point(other['goal']['x'], other['goal']['y'])):
                        continue
                    x0, y0, x1, y1 = poly.bounds
                    for x in [other['goal']['x'], (x0 + x1) / 2, x0 + 0.3 * (x1 - x0)]:
                        for y in [(y0 + y1) / 2, y0 + 0.25 * (y1 - y0), y0 + 0.75 * (y1 - y0)]:
                            for a in dict.fromkeys([other['goal']['theta_deg'], 0, 90]):
                                sp = dict(x=x, y=y, theta_deg=a)
                                sf = E.footprint(other['vertices'], sp)
                                if not free.buffer(-margin - 0.025).covers(sf):
                                    continue
                                if sf.distance(fp) < margin + 0.025 or sf.distance(E.footprint(parked['vertices'], parked['goal'])) < margin + 0.025:
                                    continue
                                if any((sf.distance(shape(g['polygon'])) < margin + 0.025 for g in s['gates'])):
                                    continue
                                stages.append(sp)
                for sp in stages:
                    st = step(state, other, sp)
                    if st is None:
                        continue
                    st = step(st, parked, parked['goal'])
                    if st is None:
                        continue
                    if sp != other['goal']:
                        st = step(st, other, other['goal'])
                    if st is None:
                        continue
                    if remaining() <= 0:
                        return dict(status='unknown', reason='public_timed_parking_budget_before_final_replay')
                    answer = dict(frames=combine_tracks(s, st[1]))
                    validation = route_check(s, answer, margin)
                    if remaining() <= 0:
                        return dict(status='unknown', reason='public_timed_parking_budget_after_final_replay')
                    if validation['status'] == 'valid':
                        return dict(status='valid', answer=answer, certificate=validation, public_parking_pose=pp, public_other_staging_pose=sp, parked_body=parked['id'], method='public candidate-only three/four-leg parking and gate scheduling', seconds=time.perf_counter() - begin)
    return dict(status='unknown', reason='public_timed_parking_exhausted')
