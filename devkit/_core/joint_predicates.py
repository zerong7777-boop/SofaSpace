# SPDX-License-Identifier: Apache-2.0
"""Public test predicates, with no constructor/private record dependency."""
from common import *
import score,time,math
from shapely.ops import unary_union
from shapely.geometry import LineString
from planner import plan as base_plan,unwrap
from certificates import cover_cut,connected,interior_material
from branch_search import plan_section,parking_plan
import dev_predicates
BASE=dev_predicates.condition_check
ISLAND_CACHE={}
LOOP_CACHE={}
BRANCH_CACHE={}
STRUCTURE_CACHE={}

def parts(g):
    return list(g.geoms) if hasattr(g, 'geoms') else [g]

def xy(p):
    return [p['x'], p['y']]

def restricted_cut(s, lo, hi, axis='y', at=7.3, bands=((-3, 3), (177, 183))):
    """Same material-point cover as certificates.cover_cut, restricted reference x."""
    free = shape(s['free'])
    v = s['body_vertices']
    rad = max((math.hypot(*p) for p in v))
    vs = v + [[0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])] for a, b in zip(v, v[1:] + v[:1])]
    for a, b in zip(v, v[1:] + v[:1]):
        n = max(1, math.ceil(math.hypot(b[0] - a[0], b[1] - a[1]) / 0.18))
        vs += [[a[0] + (b[0] - a[0]) * j / n, a[1] + (b[1] - a[1]) * j / n] for j in range(1, n)]
    vs += interior_material(v)
    if Polygon(v).covers(Point(0, 0)):
        vs += [[0, 0]]
    stack = [(lo, hi, a, b) for a, b in bands]
    count = 0
    unknown = []
    while stack:
        a, b, c, d = stack.pop()
        count += 1
        x = (a + b) / 2
        theta = (c + d) / 2
        bound = (b - a) / 2 + rad * math.radians(d - c) / 2
        px, py = (at, x) if axis == 'x' else (x, at)
        ca = math.cos(math.radians(theta))
        sn = math.sin(math.radians(theta))
        hit = False
        for vx, vy in vs:
            pt = Point(px + ca * vx - sn * vy, py + sn * vx + ca * vy)
            if not free.covers(pt) and pt.distance(free) > bound + 1e-08:
                hit = True
                break
        if hit:
            continue
        if count >= 30000 or (b - a < 0.025 and rad * math.radians(d - c) < 0.025):
            unknown.append([a, b, c, d])
            continue
        if b - a >= rad * math.radians(d - c):
            stack.extend([(a, x, c, d), (x, b, c, d)])
        else:
            stack.extend([(a, b, c, theta), (a, b, theta, d)])
    return dict(excluded=not unknown, unknown_count=len(unknown), cells=count, axis=axis, at=at, other_reference_coordinate_interval=[lo, hi], heading_bands=bands, method='Necessary material-point Lipschitz cover restricted to this reference interval, using complete actual free space; no body clipping; unresolved cells unknown')

def core_cut_mandatory(f, s, at):
    left = parts(f.intersection(box(0, 0, at, 30)))
    right = parts(f.intersection(box(at, 0, 30, 30)))
    ps = left + right
    adj = {i: [] for i in range(len(ps))}
    low = LineString([(at, 0), (at, 7.2)])
    for i, a in enumerate(ps):
        for j, b in enumerate(ps):
            if j <= i:
                continue
            hit = a.intersects(b) if (i < len(left)) == (j < len(left)) else not a.intersection(b).intersection(low).is_empty
            if hit:
                adj[i].append(j)
                adj[j].append(i)
    starts = {i for i, p in enumerate(ps) if p.covers(Point(*xy(s['start'])))}
    goals = {i for i, p in enumerate(ps) if p.covers(Point(*xy(s['goal'])))}
    seen = set(starts)
    todo = list(starts)
    while todo:
        i = todo.pop()
        for j in adj[i]:
            if j not in seen:
                seen.add(j)
                todo.append(j)
    return dict(reference_x_cut=at, excluded_cut_reference_y=[7.2, 30], endpoints_connected_when_only_below_cut_switches_allowed=bool(seen & goals), must_cross_upper_cut=bool(starts and goals and (not seen & goals)), scope='Point-space optimistic component adjacency; crossing at y=7.2 itself is allowed in the test, strengthening the negative conclusion. Valid because the origin is actual material. No finite-body feasibility inferred.')

def island_check(s, c, full, margin, seconds):
    if c['type'] != 'two_complete_island_detours':
        return BASE(s, c, full, margin, seconds)
    key = dumps([s, c, margin])
    if key in ISLAND_CACHE:
        return ISLAND_CACHE[key]
    free = shape(s['free'])
    lo, hi = c['strip_y']
    left, right = c['island_x']
    w = s['world_size']
    structural = s['kind'] == 'static' and free.is_valid and (free.geom_type == 'Polygon') and (len(free.interiors) == 1) and (0 < left < right < w) and (0 < lo < hi < w) and (s['start']['y'] > hi > lo > s['goal']['y'])
    if structural:
        structural = Polygon(free.interiors[0]).contains(LineString([(left, (lo + hi) / 2), (right, (lo + hi) / 2)]))
    if not structural:
        return dict(type=c['type'], status='violated', reason='one_solid_island_and_opposite_ports_required')
    ports = box(0, 0, w, lo).union(box(0, hi, w, w))
    routes = []
    for name, domain in [('left', ports.union(box(0, 0, left, w))), ('right', ports.union(box(right, 0, w, w)))]:
        q = plan_section(dict(s, free=mapping(free.intersection(domain))), margin, seconds=45, step=0.4)
        routes.append(dict(name=name, status=q['status'], answer=q.get('answer'), certificate=q.get('certificate')))
    result = dict(type=c['type'], status='valid' if all((q['status'] == 'valid' for q in routes)) else 'unknown', certificate=dict(routes=routes, scope='Two complete same-endpoint finite-body motions retain all shared pose gates and pass on opposite sides of one solid island; the public candidate determines every planning input.'))
    if result['status'] == 'valid':
        ISLAND_CACHE[key] = result
    return result

def lower_port_check(s, c, full, margin, seconds):
    if c['type'] != 'lower_port_pose_excursion':
        return BASE(s, c, full, margin, seconds)
    at = c['at']
    w = s['world_size']
    free = shape(s['free'])
    a = s['start']
    g = s['goal']
    lower = free.intersection(box(0, 0, w, at))
    if not a['y'] < at:
        return dict(type=c['type'], status='format_error')
    must_leave = g['y'] > at or (g['y'] < at and (not connected(lower, [a['x'], a['y']], [g['x'], g['y']])))
    cut = cover_cut(s, 'y', at, [[-3, 3], [177, 183]])
    return dict(type=c['type'], status='valid' if must_leave and cut['excluded'] else 'unknown', certificate=dict(must_leave_lower_component=must_leave, cut=cut, scope='The material reference must leave its lower start component through the stated height; horizontal attitude bands are globally excluded at that height. If the goal is in a distinct lower component it must also cross back down, retaining both gateways.'))

def loop_check(s, c, full, margin, seconds):
    if c['type'] != 'serial_two_closed_circuits':
        return lower_port_check(s, c, full, margin, seconds)
    f = shape(s['free'])
    w = s['world_size']
    cy = c['separator_y']
    ymin = c['core_y_min']
    transfer = c['transfer_x']
    if s['kind'] != 'static' or f.geom_type != 'Polygon' or len(f.interiors) != 2 or (not Polygon(s['body_vertices']).covers(Point(0, 0))):
        return dict(type=c['type'], status='violated', reason='two_holes_in_connected_free_and_material_origin_required')
    holes = sorted([Polygon(h) for h in f.interiors], key=lambda h: h.centroid.x)
    rows = []
    crossing = f.intersection(LineString([(transfer, 0), (transfer, w)]))
    segs = [x for x in parts(crossing) if x.length > 1e-08]
    interface = len(segs) == 1 and segs[0].bounds[1] >= ymin
    if not interface:
        return dict(type=c['type'], status='violated', reason='one_core_transfer_required')
    for i, oc in enumerate(c['orbits']):
        low, high = oc['strip_x']
        left, right = [0, transfer] if i == 0 else [transfer, w]
        seg = LineString([(low, cy), (high, cy)])
        core = f.intersection(box(left, ymin, right, w))
        strip = f.intersection(box(low, ymin, high, w))
        pp = [p for p in parts(strip) if p.geom_type == 'Polygon' and p.area > 1e-08]
        pp.sort(key=lambda p: p.centroid.y)
        yes = core.geom_type == 'Polygon' and len(core.interiors) == 1 and holes[i].contains(seg) and (holes[i].boundary.distance(seg) > 1e-06) and (len(pp) == 2)
        yes = yes and pp[0].bounds[3] < cy < pp[1].bounds[1] and all((p.intersection(LineString([(x, ymin), (x, w)])).length > 1e-06 for p in pp for x in [low, high]))
        mandatory = core_cut_mandatory(f, s, oc['center'][0])
        cut = restricted_cut(s, ymin, w, axis='x', at=oc['center'][0], bands=((87, 93), (267, 273)))
        rows.append(dict(side=i, structure=bool(yes), mandatory=mandatory, vertical_band_exclusion=cut))
    if not all((x['structure'] and x['mandatory']['must_cross_upper_cut'] and x['vertical_band_exclusion']['excluded'] for x in rows)):
        return dict(type=c['type'], status='unknown', structural=rows)
    key = dumps([s, c, margin])
    if key in LOOP_CACHE:
        return LOOP_CACHE[key]
    circuits = []
    for i, oc in enumerate(c['orbits']):
        cx, oy = oc['center']
        rx, ry = oc['radii']
        path = []
        for deg in range(180, -181, -15) if i == 0 else range(0, 361, 15):
            t = math.radians(deg)
            theta = math.degrees(math.atan2(ry * math.cos(t), -rx * math.sin(t))) + (180 if i == 0 else 0)
            path.append(E.pose(cx + rx * math.cos(t), oy + ry * math.sin(t), theta))
        path = unwrap(path)
        path[-1]['x'] = path[0]['x']
        path[-1]['y'] = path[0]['y']
        poly = Polygon([(p['x'], p['y']) for p in path])
        left, right = [0, transfer] if i == 0 else [transfer, w]
        winding = poly.is_valid and poly.contains(holes[i].representative_point()) and (not poly.covers(holes[1 - i].representative_point())) and all((left <= p['x'] <= right and p['y'] >= ymin for p in path))
        cc = route_check(dict(s, start=path[0], goal=path[-1]), dict(poses=path), margin)
        if not winding or cc['status'] != 'valid':
            return dict(type=c['type'], status='unknown', reason='closed_candidate_not_verified', side=i, circuit=cc)
        before = plan_section(dict(s, goal=path[0]), margin, seconds=30, step=0.35)
        after = plan_section(dict(s, start=path[-1]), margin, seconds=30, step=0.35)
        if any((q['status'] != 'valid' for q in [before, after])):
            return dict(type=c['type'], status='unknown', reason='public_fixed_port_connector_unknown', side=i, before=before['status'], after=after['status'])
        whole = unwrap(before['answer']['poses'] + path[1:] + after['answer']['poses'][1:])
        check_whole = route_check(s, dict(poses=whole), margin)
        if check_whole['status'] != 'valid':
            return dict(type=c['type'], status='unknown', reason='whole_circuit_route_not_verified', side=i, check=check_whole)
        circuits.append(dict(side=i, closed_subpath=path, closed_check=cc, own_hole_winding=-1 if i == 0 else 1, other_hole_winding=0, answer=dict(poses=whole), verification=check_whole))
    q = dict(type=c['type'], status='valid', certificate=dict(structural=rows, circuits=circuits, scope='Two serial closed-loop cores, one shared transfer, and one complete same-fixed-endpoint finite-body route containing a closed winding-one circuit in each core. Every full route crosses each core cut, where vertical bands are excluded. This does not assert every route completes a loop, changes attitude inside a loop, or forbids stationary turns in approach rooms.'))
    LOOP_CACHE[key] = q
    return q

def local_point(world, pose):
    a = -math.radians(pose['theta_deg'])
    x = world[0] - pose['x']
    y = world[1] - pose['y']
    return Point(math.cos(a) * x - math.sin(a) * y, math.sin(a) * x + math.cos(a) * y)

def cavity_check(s, c, full, margin, seconds):
    if c['type'] != 'paired_cavity_first_escape':
        return BASE(s, c, full, margin, seconds)
    if s['kind'] != 'static':
        return dict(type=c['type'], status='format_error')
    body = Polygon(s['body_vertices'])
    free = shape(s['free'])
    ca, cb = [shape(x) for x in c['cavities']]
    ma, mb = [shape(x) for x in c['mouths']]
    pa, pb = c['post_centers']
    dist = Point(pa).distance(Point(pb))
    start = s['start']
    goal = s['goal']
    rows = []
    for name, cavity, mouth, point in [('A', ca, ma, pa), ('B', cb, mb, pb)]:
        missing = cavity.boundary.difference(body.boundary.buffer(1e-07)).difference(mouth.buffer(1e-06)).length
        rows.append(dict(name=name, initially_inside=cavity.contains(local_point(point, start)), nonmouth_boundary_closed=missing < 1e-05, material_disjoint=body.intersection(cavity).area < 1e-07, center_is_solid=not free.covers(Point(point)), final_center_outside_hull=not E.footprint(s['body_vertices'], goal).convex_hull.covers(Point(point))))
    mx = ma.bounds[0]
    straight = abs(ma.bounds[2] - mx) < 1e-08
    distance = ca.distance(mb)
    borrow = cb.intersection(box(-s['world_size'], -s['world_size'], mx + dist + 1e-07, s['world_size']))
    yes = all((all((x[k] for k in ['initially_inside', 'nonmouth_boundary_closed', 'material_disjoint', 'center_is_solid', 'final_center_outside_hull'])) for x in rows)) and straight and (distance > dist + 1e-06) and (not borrow.is_empty) and (borrow.bounds[3] <= c['borrow_upper_y'] + 1e-06) and (c['borrow_upper_y'] < 0)
    return dict(type=c['type'], status='valid' if yes else 'unknown', certificate=dict(checks=rows, post_distance=dist, opposite_mouth_distance=distance, first_mouth_x=mx, borrow_bounds=list(borrow.bounds), scope='For arbitrary continuous rigid motion, fixed center separation excludes B-first and simultaneous first exits. At the first A-mouth crossing, B remains in its cavity and must occupy the stated negative-y deep region. Finite-body feasibility is separately certified by the complete motion.'))

def cavity_solid_check(s, c, full, margin, seconds):
    if c['type'] == 'paired_cavity_first_escape':
        if any((shape(s['free']).covers(Point(p)) for p in c['post_centers'])):
            return dict(type=c['type'], status='violated', reason='declared_solid_post_center_is_free')
    return cavity_check(s, c, full, margin, seconds)

def branch_check(s, c, full, margin, seconds):
    if c['type'] != 'branch_window_chain':
        return BASE(s, c, full, margin, seconds)
    if s['kind'] == 'static' or len(bodies(s)) != 1 or len(s['gates']) <= max(c['gate_indices']):
        return dict(type=c['type'], status='violated', reason='registered_two_clock_chain_missing')
    b = bodies(s)[0]
    f = shape(s['free'])
    domain = shape(c['branch_domain'])
    bf = f.intersection(domain)
    rho = c['radius']
    disk = Point(0, 0).buffer(rho / math.cos(math.pi / 128), quad_segs=32)
    if not Polygon(b['vertices']).covers(disk):
        return dict(type=c['type'], status='unknown', reason='material_disk_not_certified')
    gs = [s['gates'][i] for i in c['gate_indices']]
    polys = [shape(g['polygon']) for g in gs]
    bounds = [g.bounds for g in polys]
    w = s['world_size']
    checks = []
    for g, bb in zip(polys, bounds):
        slab = bf.intersection(box(bb[0], 0, bb[2], w))
        checks.append(g.geom_type == 'Polygon' and g.equals(box(*bb)) and (not slab.is_empty) and (slab.difference(g).area < 1e-08) and (not connected(bf.difference(g), [b['start']['x'], b['start']['y']], [b['goal']['x'], b['goal']['y']])))
    order = b['start']['x'] < bounds[0][0] < bounds[0][2] < bounds[1][0] < bounds[1][2] < b['goal']['x']
    if not all(checks) or not order:
        return dict(type=c['type'], status='violated', reason='whole_branch_slabs_and_ordered_fixed_ports_required')
    earliest = min((x[0] for x in gs[0]['open_intervals']))
    latest = max((x[1] for x in gs[1]['open_intervals']))
    available = latest - earliest
    bound = (bounds[1][2] - bounds[0][0] + 2 * rho) / s['limits']['linear_speed']
    if not available < bound - 1e-07:
        return dict(type=c['type'], status='unknown', reason='clock_lower_bound_not_strict', available=available, lower_bound=bound)
    key = dumps([s, c, margin])
    if key in BRANCH_CACHE:
        return BRANCH_CACHE[key]
    ss = deepcopy(s)
    ss['free'] = mapping(bf)
    entry = c['entry_pose']
    pre = deepcopy(ss)
    pre['bodies'][0]['goal'] = entry
    prefix = base_plan(pre, margin, seconds=35)
    releases = []
    for i in c['gate_indices']:
        released = deepcopy(ss)
        released['gates'] = [g for j, g in enumerate(s['gates']) if j != i]
        q = base_plan(released, margin, seconds=40)
        restored = route_check(ss, q['answer'], 0.01) if q['status'] == 'valid' else dict(status='unknown')
        releases.append(dict(gate=i, status=q['status'], answer=q.get('answer'), certificate=q.get('certificate'), restored=restored))
    yes = prefix['status'] == 'valid' and all((x['status'] == 'valid' and x['restored']['status'] == 'violated' for x in releases))
    q = dict(type=c['type'], status='valid' if yes else 'unknown', certificate=dict(available_time_upper_bound=available, necessary_time_lower_bound=bound, branch_domain=c['branch_domain'], prefix=prefix, releases=releases, scope='No left-to-right complete route confined to this upper branch can obey the two original clocks. The prefix is reachable and removing either upper clock admits a complete same-endpoint upper route. Retreat and switching branches remain allowed; no irreversibility or reverse-direction impossibility is asserted.'))
    BRANCH_CACHE[key] = q
    return q

def mandatory_partial_cut(f, s, at, lo, hi):
    w = s['world_size']
    lower = parts(f.intersection(box(0, 0, w, at)))
    upper = parts(f.intersection(box(0, at, w, w)))
    ps = lower + upper
    allowed = LineString([(0, at), (lo, at)]).union(LineString([(hi, at), (w, at)]))
    adj = {i: [] for i in range(len(ps))}
    for i, a in enumerate(ps):
        for j, b in enumerate(ps):
            if j <= i:
                continue
            contact = a.intersection(b)
            yes = not contact.is_empty if (i < len(lower)) == (j < len(lower)) else not contact.intersection(allowed).is_empty
            if yes:
                adj[i].append(j)
                adj[j].append(i)
    starts = {i for i, p in enumerate(ps) if p.covers(Point(s['start']['x'], s['start']['y']))}
    goals = {i for i, p in enumerate(ps) if p.covers(Point(s['goal']['x'], s['goal']['y']))}
    seen = set(starts)
    todo = list(starts)
    while todo:
        for j in adj[todo.pop()]:
            if j not in seen:
                seen.add(j)
                todo.append(j)
    return bool(starts and goals and (not seen & goals))

def branch_pose_check(s, c, full, margin, seconds):
    if c['type'] != 'lower_branch_attitude_ports':
        return branch_check(s, c, full, margin, seconds)
    f = shape(s['free'])
    solid = box(*c['solid_separator'])
    b = bodies(s)[0]
    if f.geom_type != 'Polygon' or len(f.interiors) != 1 or f.intersection(solid).area > 1e-08:
        return dict(type=c['type'], status='violated', reason='one_solid_island_separator_required')
    ss = dict(kind='static', world_size=s['world_size'], free=mapping(f.intersection(shape(c['lower_domain']))), body_vertices=b['vertices'], start=b['start'], goal=b['goal'])
    checks = []
    for port in c['ports']:
        lo, hi = port['x_interval']
        must = mandatory_partial_cut(shape(ss['free']), ss, port['at'], lo, hi)
        cover = restricted_cut(dict(ss, free=s['free']), lo, hi, axis='y', at=port['at'], bands=((-3, 3), (177, 183)))
        checks.append(dict(port=port, mandatory_for_lower_completion=must, cut=cover))
    return dict(type=c['type'], status='valid' if all((x['mandatory_for_lower_completion'] and x['cut']['excluded'] for x in checks)) else 'unknown', certificate=dict(checks=checks, scope='Every complete fixed-port route confined to the public lower branch crosses each stated local port outside both horizontal bands. This conditional statement is coupled to the separate upper branch-clock exclusion, never inferred from an author trajectory.'))

def branch_structure_check(s, c, full, margin, seconds):
    if c['type'] != 'two_branch_four_clock_structure':
        return branch_pose_check(s, c, full, margin, seconds)
    f = shape(s['free'])
    x0, y0, x1, y1 = c['solid_separator']
    w = s['world_size']
    mid = (y0 + y1) / 2
    if f.geom_type != 'Polygon' or len(f.interiors) != 1 or len(s.get('gates', [])) != 4 or (not Polygon(f.interiors[0]).covers(box(x0, y0, x1, y1))):
        return dict(type=c['type'], status='violated', reason='one_solid_separating_island_and_exactly_four_registered_clocks_required')
    ports = box(0, 0, x0, w).union(box(x1, 0, w, w))
    domains = [box(0, mid, w, w).union(ports), box(0, 0, w, mid).union(ports)]
    b = bodies(s)[0]
    checks = []
    if not b['start']['x'] < x0 < x1 < b['goal']['x']:
        return dict(type=c['type'], status='violated', reason='opposite_left_right_ports_required')
    for arm, indices in enumerate([[0, 1], [2, 3]]):
        domain = domains[arm]
        bf = f.intersection(domain)
        bounds = []
        for i in indices:
            g = s['gates'][i]
            poly = shape(g['polygon'])
            bb = poly.bounds
            bounds.append(bb)
            slab = bf.intersection(box(bb[0], 0, bb[2], w))
            windows = g['open_intervals']
            nonconstant = bool(windows) and min((a for a, z in windows)) > 0 and (max((z for a, z in windows)) < round(s['limits']['deadline'], 10))
            checks.append(dict(index=i, rectangle=poly.equals(box(*bb)), inside_central_x=x0 < bb[0] < bb[2] < x1, covers_whole_arm_slab=not slab.is_empty and slab.difference(poly).area < 1e-08, separates_arm=not connected(bf.difference(poly), [b['start']['x'], b['start']['y']], [b['goal']['x'], b['goal']['y']]), nonconstant_window=nonconstant))
        if not bounds[0][2] < bounds[1][0]:
            return dict(type=c['type'], status='violated', reason='arm_clock_order')
    if not all((all((v for k, v in q.items() if k != 'index')) for q in checks)):
        return dict(type=c['type'], status='violated', checks=checks)
    key = dumps([s, c, margin])
    if key in STRUCTURE_CACHE:
        return STRUCTURE_CACHE[key]
    lower_scene = dict(s, free=mapping(f.intersection(domains[1])))
    lower = None
    if full.get("status")=="valid" and full.get("answer"):
        check = route_check(lower_scene,full["answer"],margin)
        if check["status"]=="valid":
            lower=dict(status="valid",answer=full["answer"],certificate=check,method="replay_in_lower_arm")
    if lower is None:
        lower=base_plan(lower_scene, margin, seconds=60)
    q = dict(type=c['type'], status='valid' if lower['status'] == 'valid' else 'unknown', certificate=dict(checks=checks, lower_solution=lower, scope='The unique hole contains the full central solid separator. Across its x-span, upper and lower free arms cannot interchange; switches require an endpoint port. Four distinct rectangular clocks cover and separate their registered arm slabs, with nonconstant windows. A complete original-clock lower route is independently verified. Independent activity of the two upper clocks is proved by branch_window_chain; this condition does not claim independent lower-clock activity.'))
    STRUCTURE_CACHE[key] = q
    return q

def swap_check(s, c, full, margin, seconds):
    if c['type'] == 'identified_halfturn_requires_side':
        bs = {b['id']: b for b in bodies(s)}
        lo, hi = c['strip_y']
        rows = []
        for bid in c['body_ids']:
            b = bs[bid]
            a = b['start']['theta_deg'] % 360
            g = b['goal']['theta_deg'] % 360
            v = b['vertices']
            critical = [E.footprint(v, E.pose(0, 0, t)).bounds for t in [90, 270]]
            rows.append(dict(id=bid, opposite_horizontal_endpoints=a in [0, 180] and abs((g - a) % 360 - 180) < 1e-07, critical_heights=[x[3] - x[1] for x in critical], both_exceed_strip=all((x[3] - x[1] > hi - lo + 1e-07 for x in critical))))
        yes = bool(rows) and all((x['opposite_horizontal_endpoints'] and x['both_exceed_strip'] for x in rows))
        return dict(type=c['type'], status='valid' if yes else 'unknown', certificate=dict(checks=rows, scope='Every named identified body must pass a vertical critical attitude between opposite horizontal endpoint attitudes. At that instant its entire footprint cannot remain in the base strip. No winding direction, exact parking location, or body-free inference is assumed.'))
    if c['type'] == 'two_independent_swap_pockets':
        free = shape(s['free'])
        lo, hi = c['strip_y']
        strip = box(0, lo, s['world_size'], hi)
        side = free.difference(strip)
        pp = [side] if side.geom_type == 'Polygon' else [x for x in side.geoms if x.geom_type == 'Polygon' and x.area > 1e-08]
        if len(pp) != 2:
            return dict(type=c['type'], status='violated', reason='exactly_two_separate_side_pockets_required')
        routes = []
        for poly in pp:
            sc = dict(s, free=mapping(free.intersection(strip.union(poly))))
            q = parking_plan(sc, margin, seconds=45)
            routes.append(dict(status=q['status'], answer=q.get('answer'), certificate=q.get('certificate')))
        return dict(type=c['type'], status='valid' if all((q['status'] == 'valid' for q in routes)) else 'unknown', certificate=dict(routes=routes, scope='Either isolated side pocket alone supports the complete same-identity endpoint exchange, with the other pocket closed.'))
    return BASE(s, c, full, margin, seconds)

def identified_swap_check(s, c, full, margin, seconds):
    if c['type'] != 'single_lane_identified_order_swap':
        return swap_check(s, c, full, margin, seconds)
    bs = bodies(s)
    lo, hi = c['strip_y']
    strip = box(0, lo, s['world_size'], hi)
    free = shape(s['free'])
    allowed = strip.union(shape(c['side_zone']))
    if len(bs) != 2 or free.difference(allowed).area > 1e-08:
        return dict(type=c['type'], status='violated', reason='two_bodies_and_declared_strip_side_union_required')
    rows = []
    for b in bs:
        rho = c['radii'][b['id']]
        disk = Point(0, 0).buffer(rho / math.cos(math.pi / 128), quad_segs=32)
        g = dict(b['goal'], theta_deg=b['start']['theta_deg'])
        ss = dict(kind='static', world_size=s['world_size'], free=mapping(free.intersection(strip)), body_vertices=b['vertices'], start=b['start'], goal=g)
        q = route_check(ss, dict(poses=[b['start'], g]), margin)
        rows.append(dict(id=b['id'], material_disk=Polygon(b['vertices']).covers(disk), position_only_translation=q['status']))
    reverse = (bs[0]['start']['x'] - bs[1]['start']['x']) * (bs[0]['goal']['x'] - bs[1]['goal']['x']) < 0
    bound = 2 * sum(c['radii'].values())
    yes = reverse and hi - lo < bound - 1e-07 and all((x['material_disk'] and x['position_only_translation'] == 'valid' for x in rows))
    return dict(type=c['type'], status='valid' if yes else 'unknown', certificate=dict(checks=rows, order_reverses=reverse, strip_width=hi - lo, no_passing_threshold=bound, scope='The two identified material disks cannot reverse x-order while all material stays in the strip. Each body alone can translate between its endpoint positions with its initial attitude retained; that relaxed individual witness does not satisfy or waive any separate terminal-rotation obligation.'))

HANDLERS={
 'two_complete_island_detours':island_check,
 'lower_port_pose_excursion':lower_port_check,
 'serial_two_closed_circuits':loop_check,
 'paired_cavity_first_escape':cavity_solid_check,
 'branch_window_chain':branch_check,
 'lower_branch_attitude_ports':branch_pose_check,
 'two_branch_four_clock_structure':branch_structure_check,
 'single_lane_identified_order_swap':identified_swap_check,
 'identified_halfturn_requires_side':swap_check,
 'two_independent_swap_pockets':swap_check}
def condition_check(s,c,full,margin,seconds):
    return HANDLERS.get(c['type'],BASE)(s,c,full,margin,seconds)
def install():
    score.condition_check=condition_check
