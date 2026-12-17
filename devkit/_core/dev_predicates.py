# SPDX-License-Identifier: Apache-2.0
from common import *
import score,time
from shapely.ops import unary_union
from shapely.geometry import LineString
from planner import plan_static
from certificates import heading_band_superset,connected
OLD=OLD_CHECK=score.condition_check
CACHE={}

def branch_check(s, c, full, margin, seconds):
    if c['type'] != 'three_complete_slab_branches':
        return OLD(s, c, full, margin, seconds)
    if s['kind'] != 'static':
        return dict(type=c['type'], status='format_error')
    free = shape(s['free'])
    w = s['world_size']
    xl, xr = c['internal_x_cuts']
    yl, yh = c['middle_y_limits']
    structural = []
    structural.append(dict(check='connected_polygon_with_exactly_two_holes', passed=free.is_valid and free.geom_type == 'Polygon' and (len(free.interiors) == 2)))
    structural.append(dict(check='opposite_fixed_endpoint_ports', passed=0 < xl < xr < w and 0 < yl < yh < w and (s['start']['x'] < xl) and (s['goal']['x'] > xr)))
    if not all((z['passed'] for z in structural)):
        return dict(type=c['type'], status='violated', structural=structural)
    holes = [Polygon(z) for z in free.interiors]
    separators = [LineString([(xl, y), (xr, y)]) for y in [yl, yh]]
    owners = [[i for i, h in enumerate(holes) if h.contains(line) and line.distance(h.boundary) > 1e-06] for line in separators]
    structural.append(dict(check='distinct_solid_separators_across_whole_strip', passed=all((len(x) == 1 for x in owners)) and owners[0] != owners[1]))
    strip = free.intersection(box(xl, 0, xr, w))
    parts = [strip] if strip.geom_type == 'Polygon' else [z for z in strip.geoms if z.geom_type == 'Polygon' and z.area > 1e-08]
    parts = sorted(parts, key=lambda z: z.centroid.y)
    three = len(parts) == 3
    if three:
        three = parts[0].bounds[3] < yl and parts[1].bounds[1] > yl and (parts[1].bounds[3] < yh) and (parts[2].bounds[1] > yh)
        three = three and all((z.intersection(LineString([(x, 0), (x, w)])).length > 1e-06 for z in parts for x in [xl, xr]))
    structural.append(dict(check='three_separated_through_components_in_internal_strip', passed=three))
    for side, domain, endpoint in [('left', box(0, 0, xl, w), s['start']), ('right', box(xr, 0, w, w), s['goal'])]:
        port = free.intersection(domain)
        structural.append(dict(check=side + '_connected_port_contains_full_endpoint', passed=port.geom_type == 'Polygon' and port.covers(E.footprint(s['body_vertices'], endpoint))))
    if not all((z['passed'] for z in structural)):
        return dict(type=c['type'], status='violated', structural=structural)
    key = dumps([s, c, margin])
    if key in CACHE:
        return CACHE[key]
    free = shape(s['free'])
    w = s['world_size']
    xl, xr = c['internal_x_cuts']
    yl, yh = c['middle_y_limits']
    ports = box(0, 0, xl, w).union(box(xr, 0, w, w))
    domains = [ports.union(box(0, yh, w, w)), ports.union(box(0, yl, w, yh)), ports.union(box(0, 0, w, yl))]
    routes = []
    for label, domain in zip(['upper', 'middle', 'lower'], domains):
        q = plan_static(dict(s, free=mapping(free.intersection(domain))), margin, seconds=20, step=0.35)
        routes.append(dict(branch=label, status=q['status'], answer=q.get('answer'), certificate=q.get('certificate')))
    result = dict(type=c['type'], status='valid' if all((q['status'] == 'valid' for q in routes)) else 'unknown', certificate=dict(structural=structural, routes=routes, scope='Two distinct solid holes separate exactly three physical through-components across the declared internal strip. Each complete finite-body motion has the same fixed endpoints in opposite connected ports. Shared prefix/suffix is permitted outside the cuts. No body-free point-route inference.'))
    CACHE[key] = result
    return result

def flip_condition(s, c, full, margin, seconds):
    if c['type'] == 'critical_heading_vertical_excursion':
        if s['kind'] != 'static' or abs(s['start']['theta_deg']) > 1e-08 or abs(s['goal']['theta_deg'] - 180) > 1e-08:
            return dict(type=c['type'], status='format_error')
        tests = []
        restricted = box(0, 0, s['world_size'], c['above'])
        for theta in [90, 270]:
            sup = heading_band_superset(s, theta, 0)
            tests.append(dict(theta=theta, excluded=sup.intersection(restricted).is_empty))
        ok = all((z['excluded'] for z in tests))
        return dict(type=c['type'], status='valid' if ok else 'unknown', certificate=dict(checks=tests, scope='Every continuous half turn hits 90 or 270 degrees; both critical headings require reference y above the declared bound.'))
    if c['type'] == 'two_actual_through_channels':
        if s['kind'] != 'static':
            return dict(type=c['type'], status='format_error')
        free = shape(s['free'])
        at = c['at']
        sec = free.intersection(LineString([(at, 0), (at, s['world_size'])]))
        parts = [z for z in getattr(sec, 'geoms', [sec]) if z.length > 1e-06]
        origin = Polygon(s['body_vertices']).covers(Point(0, 0))
        cross = min(s['start']['x'], s['goal']['x']) > at > c['escape_cut']
        holes = [Polygon(h) for h in free.interiors] if free.geom_type == 'Polygon' else []
        solid = any((h.contains(Point(at, c['separation_y'])) for h in holes))
        split = len(parts) == 2 and sorted(parts, key=lambda z: z.bounds[1])[0].bounds[3] < c['separation_y'] < sorted(parts, key=lambda z: z.bounds[1])[1].bounds[1]
        core = OLD(s, dict(type='critical_heading_requires_escape', reference_x_cut=c['escape_cut']), full, margin, seconds)
        ok = origin and cross and solid and split and (core['status'] == 'valid')
        routes = []
        if ok:
            xl, xr = c['channel_strip_x']
            yb, yt = c['island_y_bounds']
            w = s['world_size']
            ports = box(0, 0, xl, w).union(box(xr, 0, w, w))
            for label, domain in [('upper', ports.union(box(0, yt, w, w))), ('lower', ports.union(box(0, 0, w, yb)))]:
                q = plan_static(dict(s, free=mapping(free.intersection(domain))), margin, seconds=20, step=0.35)
                routes.append(dict(branch=label, status=q['status'], answer=q.get('answer'), certificate=q.get('certificate')))
            ok = all((z['status'] == 'valid' for z in routes))
        return dict(type=c['type'], status='valid' if ok else 'unknown', certificate=dict(material_origin=origin, mandatory_out_and_back_crossing=cross, solid_island_on_cut=solid, exactly_two_channels=split, escape_dependency=core, routes=routes, scope='Every complete motion crosses one of these two channels outbound and back. Two separately verified complete finite-body motions use the upper or lower slab respectively in the declared strip, preserving the same fixed endpoints. Neither unique branch choice nor branch alternation is required.'))
    return OLD(s, c, full, margin, seconds)

def restoration_condition(s, c, full, margin, seconds):
    if c['type'] != 'selective_intergate_restoration':
        return OLD_CHECK(s, c, full, margin, seconds)

    def bad(reason):
        return dict(type=c['type'], status='unknown', reason=reason)
    if s['kind'] != 'dynamic' or len(bodies(s)) != 2 or len(s['gates']) != 2:
        return bad('two_bodies_two_gates_required')
    bs = {b['id']: b for b in bodies(s)}
    if set(bs) != {'T', 'F'}:
        return bad('public_identified_roles_required')
    free = shape(s['free'])
    gs = [shape(g['polygon']) for g in s['gates']]
    closed = free.difference(unary_union(gs))
    comps = [closed] if closed.geom_type == 'Polygon' else list(closed.geoms)
    if len(comps) != 3 or any((q.geom_type != 'Polygon' for q in comps)):
        return bad('three_closed_gate_components_required')

    def inside(p):
        return next((i for i, q in enumerate(comps) if q.covers(Point(p['x'], p['y']))), None)
    left, mid, right = (inside(bs['T']['start']), inside(bs['F']['start']), inside(bs['T']['goal']))
    if None in [left, mid, right] or len({left, mid, right}) != 3 or inside(bs['F']['goal']) != mid:
        return bad('component_endpoint_roles')
    adj = [{i for i, q in enumerate(comps) if q.intersection(g).length > 1e-07} for g in gs]
    if adj != [{left, mid}, {mid, right}]:
        return bad('not_a_chain')
    wa, wb = [g['open_intervals'] for g in s['gates']]
    if len(wa) != 1 or len(wb) != 2:
        return bad('single_main_entry_two_aux_exit_return_windows')
    a0, a1 = wa[0]
    b0, b1 = wb[0]
    b2, b3 = wb[1]
    critical = c['critical_time']
    if not 0 <= b0 < b1 < a0 < a1 < critical < b2 < b3 <= s['limits']['deadline']:
        return bad('window_order')
    area = sum((Polygon(b['vertices']).area for b in bs.values()))
    if not area > comps[mid].area + 1e-06:
        return bad('middle_can_hold_both_by_area_bound')
    radius = c['auxiliary_inscribed_radius']
    disk = Point(0, 0).buffer(radius / math.cos(math.pi / 128), quad_segs=32)
    if not Polygon(bs['F']['vertices']).covers(disk):
        return bad('inscribed_disk_not_material')
    x = c['selective_cut_x']
    section = free.intersection(LineString([(x, 0), (x, s['world_size'])]))
    if section.geom_type != 'LineString' or section.length >= 2 * radius - 1e-06:
        return bad('auxiliary_can_cross_selective_cut')
    if not bs['T']['start']['x'] < x < bs['F']['start']['x'] or gs[0].bounds[0] > x or gs[0].bounds[2] < x:
        return bad('cut_not_between_roles')
    for bid, endpoint, ci in [('T', 'start', left), ('T', 'goal', right), ('F', 'start', mid), ('F', 'goal', mid)]:
        p = bs[bid][endpoint]
        if comps[ci].boundary.distance(Point(p['x'], p['y'])) <= 0.1:
            return bad('endpoint_component_tolerance')
    return dict(type=c['type'], status='valid', certificate=dict(closed_component_count=3, component_areas=[q.area for q in comps], body_area_sum=area, middle_area=comps[mid].area, selective_cut_length=section.length, auxiliary_disk_diameter=2 * radius, critical_time=critical, necessary_order='F must leave the middle through B in the first B window; T occupies the middle at critical time; F must return to its fixed middle goal in the second B window.', scope='Global occupancy and early/late crossing obligations. No unique intermediate path, exact departure time, or unnecessary sequential schedule claimed.'))

def condition(s, c, full, margin, seconds):
    if c['type'] == 'selective_intergate_restoration':
        q = restoration_condition(s, c, full, margin, seconds)
        if q.get('reason') in ['two_bodies_two_gates_required', 'three_closed_gate_components_required', 'not_a_chain']:
            q['status'] = 'violated'
            q['scope'] = 'The declared public two-gate three-component chain predicate is false.'
        return q
    return OLD_CHECK(s, c, full, margin, seconds)

def restoration_profile_condition(s, c, full, margin, seconds):
    if c['type'] == 'start_chamber_pose_cut':
        ss = score.static_main(s)
        free = shape(s['free'])
        at = c['at']
        below = free.intersection(box(0, 0, s['world_size'], at))
        parts = list(below.geoms) if hasattr(below, 'geoms') else [below]
        start = Point(ss['start']['x'], ss['start']['y'])
        goal = Point(ss['goal']['x'], ss['goal']['y'])
        region = next((p for p in parts if p.covers(start)), None)
        if region is None or region.covers(goal) or (not Polygon(ss['body_vertices']).covers(Point(0, 0))):
            return dict(type=c['type'], status='unknown', reason='not_a_required_start_component_exit')
        cut = region.intersection(LineString([(0, at), (s['world_size'], at)]))
        tests = []
        for theta in c['forbidden_headings']:
            sup = heading_band_superset(ss, theta, c['heading_neighbourhood_half_width_deg'])
            tests.append(dict(theta=theta, excluded=sup.intersection(cut).is_empty))
        ok = not cut.is_empty and all((z['excluded'] for z in tests))
        return dict(type=c['type'], status='valid' if ok else 'unknown', certificate=dict(cut=mapping(cut), start_component=mapping(region), angle_tests=tests, argument='The material reference point starts in this lower connected component and must reach a goal outside it. Its only exit through the free-space boundary of this sublevel component is the indicated cut; all declared heading bands are excluded on that cut.'))
    if c['type'] == 'final_settlement_blocks_auxiliary_return':
        core = restoration_condition(s, c['occupancy_condition'], full, margin, seconds)
        if core['status'] != 'valid':
            return dict(type=c['type'], status='unknown', reason='occupancy_dependency_not_certified')
        bs = {b['id']: b for b in bodies(s)}
        r = c['auxiliary_inscribed_radius']
        disk = Point(0, 0).buffer(r / math.cos(math.pi / 128), quad_segs=32)
        if not Polygon(bs['F']['vertices']).covers(disk):
            return dict(type=c['type'], status='unknown', reason='material_disk')
        free = shape(s['free'])
        obstacle = E.footprint(bs['T']['vertices'], bs['T']['goal'])
        allowed = free.difference(obstacle).buffer(-r, quad_segs=32)
        closed = free.difference(unary_union([shape(g['polygon']) for g in s['gates']]))
        parts = list(closed.geoms) if hasattr(closed, 'geoms') else [closed]
        right = next((p for p in parts if p.covers(Point(bs['T']['goal']['x'], bs['T']['goal']['y']))))
        gp = Point(bs['F']['goal']['x'], bs['F']['goal']['y'])
        aparts = list(allowed.geoms) if hasattr(allowed, 'geoms') else [allowed]
        reached = [p for p in aparts if p.covers(gp)]
        disjoint = bool(reached) and all((p.intersection(right).is_empty for p in reached))
        return dict(type=c['type'], status='valid' if disjoint else 'unknown', certificate=dict(auxiliary_radius=r, goal_reachable_component_count=len(reached), goal_component_disjoint_from_critical_right_room=disjoint, scope='F must finish its necessary right-to-middle migration before T permanently settles at the fixed terminal pose. F may still adjust its exact pose within the middle room afterward; earlier reversible T visits are allowed.', dependency='selective_intergate_restoration', disk_center_space='Negative polygon buffer with round joins: outward obstacle arcs are inscribed chords, so the free center set is conservative for a material disk.'))
    return condition(s, c, full, margin, seconds)


THETA_TYPES={'three_complete_slab_branches'}
FLIP_TYPES={'critical_heading_vertical_excursion','two_actual_through_channels'}
RESTORATION_TYPES={'selective_intergate_restoration','start_chamber_pose_cut','final_settlement_blocks_auxiliary_return'}
def condition_check(scene,condition_spec,full,margin,seconds):
    typ=condition_spec.get('type')
    if typ in THETA_TYPES:return branch_check(scene,condition_spec,full,margin,seconds)
    if typ in FLIP_TYPES:return flip_condition(scene,condition_spec,full,margin,seconds)
    if typ in RESTORATION_TYPES:return restoration_profile_condition(scene,condition_spec,full,margin,seconds)
    return OLD(scene,condition_spec,full,margin,seconds)

def install():
    score.condition_check=condition_check
