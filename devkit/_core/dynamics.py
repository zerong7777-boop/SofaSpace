# SPDX-License-Identifier: Apache-2.0
"""SofaSpace geometry primitives for development scoring."""
import json, math, numpy as np, shapely
from copy import deepcopy
from shapely.geometry import shape, Polygon, Point, box

from engine import interpolate, footprint, route_certificate
MIN_CLEARANCE = 0.01
CONTRACT = {'max_poses': 160, 'coordinate_range': [-20, 250], 'angle_range': [-1440, 1440], 'min_clearance': 0.01, 'endpoint_position': 0.1, 'endpoint_angle': 2.0, 'sample_steps': [0.025, 0.0125, 0.00625], 'max_samples': 300000, 'area_tol': 1e-08, 'interpolation': 'linear x,y,explicit unwrapped theta; arbitrary retreat allowed', 'endpoint_position_tolerance': 0.1, 'endpoint_angle_tolerance_deg': 2.0}

def pose_array(poses):
    return np.asarray([[p["x"], p["y"], p["theta_deg"]] for p in poses], dtype=float)

def densify(body, path, step, max_samples=20000):
    path = np.asarray(path, dtype=float)
    radius = float(np.linalg.norm(body, axis=1).max())
    pieces, locations = [], []
    total = 0
    for i, (a, b) in enumerate(zip(path[:-1], path[1:])):
        bound = np.linalg.norm(b[:2] - a[:2]) + radius * abs(math.radians(b[2] - a[2]))
        n = max(1, int(math.ceil(bound / step)))
        total += n + (i == len(path) - 2)
        if total > max_samples:
            raise ValueError("checking_budget_exceeded")
        u = np.arange(n + (i == len(path) - 2), dtype=float) / n
        pieces.append(a[None, :] + u[:, None] * (b - a)[None, :])
        locations.extend((i + 1, float(v)) for v in u)
    return np.concatenate(pieces), locations

def transformed_vertices(body, poses):
    body = np.asarray(body, dtype=float)
    poses = np.atleast_2d(poses)
    theta = np.deg2rad(poses[:, 2])
    c, s = np.cos(theta)[:, None], np.sin(theta)[:, None]
    x = c * body[:, 0] - s * body[:, 1] + poses[:, 0, None]
    y = s * body[:, 0] + c * body[:, 1] + poses[:, 1, None]
    return np.stack([x, y], axis=-1)

def endpoint_check(scene, path):
    details = []
    for actual, label in [(path[0], "start"), (path[-1], "goal")]:
        target = pose_array([scene[label]])[0]
        position = float(np.linalg.norm(actual[:2] - target[:2]))
        angle = abs(float((actual[2] - target[2] + 180) % 360 - 180))
        details.append({"endpoint": label, "position_error": position, "angle_error_deg": angle})
    return {"passed": all(d["position_error"] <= CONTRACT["endpoint_position_tolerance"] and
                          d["angle_error_deg"] <= CONTRACT["endpoint_angle_tolerance_deg"] for d in details),
            "details": details}

def moving_pose(gate, times):
    motion = np.asarray(gate['motion'], float)  # t, x, y, explicit unwrapped angle
    return np.column_stack([np.interp(times, motion[:, 0], motion[:, k]) for k in (1, 2, 3)])

def polygon(body, pose):
    return shapely.polygons(transformed_vertices(body, pose_array([pose])))[0]

def continuous_path(scene, body, poses, other=None, timed=False, margin=MIN_CLEARANCE):
    """Conservative displacement bounds over each interpolated interval.

    Uses double-precision geometry plus a numerical slack, not exact arithmetic.
    Unresolved intervals are rejected, never called physically impossible.
    """
    free = shape(scene["free"])
    v = np.asarray(body, float)
    radius = float(np.linalg.norm(v, axis=1).max())
    edges = []
    gates = scene.get("gates", []) if timed else []
    all_cuts = sorted({float(row[0]) for g in gates for row in g["motion"]})
    for index, (p, q) in enumerate(zip(poses, poses[1:]), 1):
        a = np.array([p["x"], p["y"], p["theta_deg"]], float)
        b = np.array([q["x"], q["y"], q["theta_deg"]], float)
        ta, tb = (float(p["t"]), float(q["t"])) if timed else (0.0, 1.0)
        if tb <= ta:
            return dict(accepted=False, reason="nonpositive_time")
        cuts = [ta] + [t for t in all_cuts if ta < t < tb] + [tb]
        for t0, t1 in zip(cuts, cuts[1:]):
            u0, u1 = (t0-ta)/(tb-ta), (t1-ta)/(tb-ta)
            qa, qb = a+u0*(b-a), a+u1*(b-a)
            body_bound = float(np.linalg.norm(qb[:2]-qa[:2]) +
                               radius*abs(math.radians(qb[2]-qa[2])))
            gate_bounds = []
            for gate in gates:
                ga, gb = moving_pose(gate, [t0, t1])
                rr = float(np.linalg.norm(gate["body_vertices"], axis=1).max())
                gate_bounds.append(float(np.linalg.norm(gb[:2]-ga[:2]) +
                                         rr*abs(math.radians(gb[2]-ga[2]))))
            bound = body_bound + max(gate_bounds, default=0.0)
            accepted = False
            for spatial_step in (.02, .005, .001):
                n = max(1, math.ceil(bound/spatial_step))
                if n > 150000:
                    return dict(accepted=False, reason="validation_resource_limit")
                us = np.linspace(0.0, 1.0, n+1)
                points = qa + us[:, None]*(qb-qa)
                polys = shapely.polygons(transformed_vertices(v, points))
                covered = bool(shapely.covered_by(polys, free).all())
                distances = shapely.distance(polys, free.boundary)
                if other is not None:
                    covered &= bool(shapely.disjoint(polys, other).all())
                    distances = np.minimum(distances, shapely.distance(polys, other))
                for gate in gates:
                    gp = shapely.polygons(transformed_vertices(
                        gate["body_vertices"], moving_pose(gate, t0+us*(t1-t0))))
                    covered &= bool(shapely.disjoint(polys, gp).all())
                    distances = np.minimum(distances, shapely.distance(polys, gp))
                lower = float(distances.min()) - bound/(2*n)
                accepted = covered and lower >= margin+1e-7
                if accepted or not covered:
                    break
            edges.append(dict(segment=index, interval=[t0, t1],
                              samples=n+1, covered=covered, lower_clearance=lower,
                              accepted=accepted))
            if not accepted:
                return dict(accepted=False, edges=edges,
                            reason="collision_or_unresolved_clearance")
    return dict(accepted=True, lower_clearance=min(
        (x["lower_clearance"] for x in edges), default=float("inf")), edges=edges,
        claim="floating_geometry_with_displacement_bound_not_exact_proof")

def continuous(scene, answer, margin=MIN_CLEARANCE):
    if scene["kind"] != "multi_rearrange":
        return continuous_path(scene, scene["body_vertices"], answer["poses"],
                               timed=scene["kind"] == "multi_dynamic", margin=margin)
    states = {n: deepcopy(o["start"]) for n, o in scene["objects"].items()}
    records = []
    for idx, action in enumerate(answer["actions"], 1):
        name = action["object"]
        other = shapely.union_all([polygon(o["body_vertices"], states[n])
                                  for n, o in scene["objects"].items() if n != name])
        points = deepcopy(action["poses"])
        current = deepcopy(states[name])
        current["theta_deg"] = points[0]["theta_deg"] + (
            current["theta_deg"]-points[0]["theta_deg"]+180) % 360-180
        result = continuous_path(scene, scene["objects"][name]["body_vertices"],
                                 [current]+points, other=other, margin=margin)
        records.append(dict(action=idx, object=name, result=result))
        if not result["accepted"]:
            return dict(accepted=False, actions=records)
        states[name] = deepcopy(points[-1])
    return dict(accepted=True, actions=records,
                lower_clearance=min(x["result"]["lower_clearance"] for x in records))

def evaluate(scene,answer,steps=None):
    r=dict(format_pass=False,success=False,status='format_error')
    try:
        a=json.loads(answer) if isinstance(answer,str) else answer
        if not isinstance(a,dict) or set(a)!={'poses'}:raise ValueError('top_keys')
        pp=a['poses']
        if not isinstance(pp,list) or not 2<=len(pp)<=160:raise ValueError('pose_count')
        for p in pp:
            if not isinstance(p,dict) or set(p)!={'x','y','theta_deg'}:raise ValueError('pose_keys')
            if any(type(v) not in (int,float) or not math.isfinite(v) for v in p.values()):raise ValueError('nonfinite_or_nonnumeric')
            if not(-20<=p['x']<=250 and -20<=p['y']<=250 and -1440<=p['theta_deg']<=1440):raise ValueError('pose_range')
        path=pose_array(pp);free=shape(scene['free']);checks=[]
        for step in (steps or CONTRACT['sample_steps']):
            samples,locations=densify(scene['body_vertices'],path,step,max_samples=300000)
            polygons=shapely.polygons(transformed_vertices(scene['body_vertices'],samples))
            outside=shapely.area(shapely.difference(polygons,free))
            distances=shapely.distance(polygons,free.boundary);bad=outside>1e-8
            c=dict(step=step,sample_count=len(samples),collision=bool(bad.any()),min_clearance=float(distances.min()),max_outside_area=float(outside.max()))
            if c['collision']:
                j=int(np.flatnonzero(bad)[0]);seg,u=locations[j]
                c.update(first_segment=seg,first_u=u,first_pose=samples[j].tolist())
            checks.append(c)
        ep=endpoint_check(scene,path);margin=min(c['min_clearance'] for c in checks)
        status='collision' if any(c['collision'] for c in checks) else 'endpoint_error' if not ep['passed'] else 'clearance_shortfall' if margin<.01 else 'success'
        r.update(format_pass=True,checks=checks,endpoints=ep,min_clearance=margin,status=status,success=status=='success')
    except (ValueError,TypeError,KeyError,IndexError,OverflowError) as exc:
        r['error']=str(exc)
        if str(exc)=='checking_budget_exceeded':r['status']='evaluation_resource_limit'
    return r

def verify(scene,answer,margin=.01):
    sampled=evaluate(scene,answer)
    cert=continuous(scene,answer,margin) if sampled.get('success') else None
    return dict(accepted=bool(sampled.get('success') and cert and cert['accepted']),sampled=sampled,continuous=cert)

def getpose(frames,t,obj):
    seq=[(f['t'],f['poses'][obj]) for f in frames if obj in f['poses']]
    if t<=seq[0][0]:return seq[0][1]
    for (a,p),(b,q) in zip(seq,seq[1:]):
        if t<=b:return interpolate(p,q,(t-a)/(b-a))
    return seq[-1][1]

def trajectory_check(s,frames,margin):
    bodies=s['bodies'];free=shape(s['free']);gates=s['gates'];out=[];max_collision=0.;lower=1e9;speed_ok=True;end_ok=True
    for b in bodies:
        route=[f['poses'][b['id']] for f in frames];ss=dict(s,body_vertices=b['vertices'],start=b['start'],goal=b['goal']);cert=route_certificate(ss,route,margin);ind=verify(ss,{'poses':route},margin=margin);out.append(dict(id=b['id'],certificate=cert,independent=ind));lower=min(lower,cert['lower_clearance']);max_collision=max(max_collision,cert['max_outside_area']);end_ok &= route[0]==b['start'] and route[-1]==b['goal']
        for f,g in zip(frames,frames[1:]):
            dt=g['t']-f['t'];p=f['poses'][b['id']];q=g['poses'][b['id']]
            speed_ok &= dt>0 and math.hypot(p['x']-q['x'],p['y']-q['y'])<=2*dt+1e-7 and abs(((q['theta_deg']-p['theta_deg']+180)%360)-180)<=45*dt+1e-7
    times=sorted(set([f['t'] for f in frames]+[t for g in gates for ab in g['open_intervals'] for t in ab if frames[0]['t']<t<frames[-1]['t']]))
    pair_lower=1e9;gate_lower=1e9;gate_hits=0;pair_hits=0
    for t0,t1 in zip(times,times[1:]):
        n=max(1,math.ceil((t1-t0)/.02));dt=(t1-t0)/n
        for j in range(n):
            t=t0+(j+.5)*dt;polys=[];bounds=[]
            for b in bodies:
                p=getpose(frames,t,b['id']);polys.append(footprint(b['vertices'],p));a=getpose(frames,t-dt/2,b['id']);z=getpose(frames,t+dt/2,b['id']);radius=max(math.hypot(*x) for x in b['vertices']);bounds.append((math.hypot(z['x']-a['x'],z['y']-a['y'])+radius*math.radians(abs(((z['theta_deg']-a['theta_deg']+180)%360)-180)))/2)
            if len(polys)>1:
                dist=polys[0].distance(polys[1])-sum(bounds);pair_lower=min(pair_lower,dist);area=polys[0].intersection(polys[1]).area;max_collision=max(max_collision,area);pair_hits+=area>.001
            for gate in gates:
                if any(a<=t<=b for a,b in gate['open_intervals']):continue
                gp=shape(gate['polygon'])
                for poly,bd in zip(polys,bounds):
                    gate_lower=min(gate_lower,poly.distance(gp)-bd);area=poly.intersection(gp).area;max_collision=max(max_collision,area);gate_hits+=area>.001
    lower=min(lower,pair_lower,gate_lower)
    return dict(accepted=all(x['certificate']['accepted'] and x['independent']['accepted'] for x in out) and lower>=margin-1e-7 and speed_ok and end_ok and frames[-1]['t']<=s['limits']['deadline'],lower_clearance=lower,max_outside_area=max_collision,body_checks=out,pair_lower=pair_lower,gate_lower=gate_lower,pair_hits=pair_hits,gate_hits=gate_hits,speed_ok=speed_ok,endpoints_ok=end_ok,time_end=frames[-1]['t'],method='piecewise pose interpolation; midpoint Lipschitz bound on each <=0.02s interval, split at clock events; independent static scorer per body')

