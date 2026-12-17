# SPDX-License-Identifier: Apache-2.0
"""SofaSpace geometry primitives for development scoring."""
import json, math, numpy as np, shapely
from copy import deepcopy
from shapely.geometry import shape, Polygon, Point, box

def pose(x, y, t=0):
    return dict(x=round(x, 6), y=round(y, 6), theta_deg=round(t, 6))

def footprint(body, p):
    a = math.radians(p["theta_deg"])
    c, s = math.cos(a), math.sin(a)
    return Polygon([(p["x"]+c*x-s*y, p["y"]+s*x+c*y) for x,y in body])

def interpolate(p, q, u):
    return {k: p[k]+u*(q[k]-p[k]) for k in ("x","y","theta_deg")}

def route_certificate(scene, route, margin=.50):
    """Lipschitz displacement cover; positive result covers every interpolation point."""
    free = shape(scene["free"])
    body = scene["body_vertices"]
    radius = max(math.hypot(x,y) for x,y in body)
    edges = []
    for i, (p,q) in enumerate(zip(route, route[1:])):
        length = math.hypot(q["x"]-p["x"],q["y"]-p["y"])
        bound = length+radius*abs(math.radians(q["theta_deg"]-p["theta_deg"]))
        n = max(1, math.ceil(bound/.10))
        minimum = float("inf")
        largest = 0
        witness = None
        for j in range(n+1):
            u = j/n
            poly = footprint(body, interpolate(p,q,u))
            area = poly.difference(free).area
            if area > largest:
                largest = area
                witness = dict(segment=i,u=u,pose=interpolate(p,q,u),outside_area=area)
            minimum = min(minimum, poly.distance(free.boundary))
        lower = minimum-bound/(2*n)
        edges.append(dict(segment=i,intervals=n,sampled_min_clearance=minimum,
                          displacement_bound=bound/(2*n),lower_clearance=lower,
                          max_outside_area=largest,witness=witness))
    accepted = bool(edges and all(e["max_outside_area"]<1e-9 and e["lower_clearance"]>=margin for e in edges))
    return dict(accepted=accepted,required_clearance=margin,
                lower_clearance=min(e["lower_clearance"] for e in edges),
                max_outside_area=max(e["max_outside_area"] for e in edges),edges=edges,
                scope="Floating geometry with conservative inter-sample displacement bound; not exact arithmetic.")

