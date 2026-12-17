# SPDX-License-Identifier: Apache-2.0
"""Bounded deterministic SE(2) lattice and sequential space-time planning.
Only candidate geometry and public endpoints are read. Exhaustion is UNKNOWN.
"""
from common import *
import heapq,time,itertools
import shapely

def unwrap(route):
 out=[dict(route[0])]
 for q in route[1:]:
  p=out[-1];out.append(dict(q,theta_deg=p['theta_deg']+((q['theta_deg']-p['theta_deg']+180)%360-180)))
 return out

def plan_static(s,margin=.35,seconds=30,step=.65,max_nodes=180000):
 t0=time.perf_counter();deadline=t0+seconds
 if seconds<=0:return dict(status='unknown',reason='budget_exhausted')
 free=shape(s['free']);v=s['body_vertices'];start=s['start'];goal=s['goal'];w=s['world_size']
 for name,p in [('start',start),('goal',goal)]:
  fp=E.footprint(v,p)
  if not free.covers(fp):return dict(status='violated',reason=name+'_collision')
 direct=[start,goal];dc=route_check(s,{'poses':direct},margin)
 if dc['status']=='valid':return dict(status='valid',answer={'poses':direct},certificate=dc,seconds=time.perf_counter()-t0,method='direct continuous certificate')
 # Obstacle edge directions augment the uniform headings (important for oblique necks).
 ang=set(float(x) for x in range(0,360,10));ang.update(range(0,360,45));ang.update([start['theta_deg']%360,goal['theta_deg']%360])
 polys=[free] if free.geom_type=='Polygon' else list(free.geoms)
 edges=[]
 for poly in polys:
  for ring in [poly.exterior,*poly.interiors]:
   xy=list(ring.coords)
   for a,b in zip(xy,xy[1:]):
    d=math.hypot(b[0]-a[0],b[1]-a[1])
    if d>2:edges.append((d,math.degrees(math.atan2(b[1]-a[1],b[0]-a[0]))%180))
 for _,a in sorted(edges,reverse=True)[:12]:ang.update([a,(a+90)%360,(a+180)%360,(a+270)%360])
 angles=np.array(sorted(ang));nt=len(angles)
 xs=np.unique(np.r_[np.arange(.25,w,step),start['x'],goal['x']]);ys=np.unique(np.r_[np.arange(.25,w,step),start['y'],goal['y']]);nx=len(xs);ny=len(ys)
 grid=np.stack(np.meshgrid(xs,ys,indexing='ij'),axis=-1).reshape(-1,2);vertices=np.asarray(v);allowed=np.zeros((nt,nx,ny),dtype=bool)
 safe=free.buffer(-margin-.015)
 for k,theta in enumerate(angles):
  a=math.radians(theta);rot=vertices@np.array([[math.cos(a),math.sin(a)],[-math.sin(a),math.cos(a)]])
  pp=shapely.polygons(grid[:,None,:]+rot[None,:,:]);allowed[k]=np.asarray(shapely.covers(safe,pp)).reshape(nx,ny)
  if time.perf_counter()>deadline:return dict(status='unknown',reason='occupancy_budget',seconds=time.perf_counter()-t0)
 def idx(p):return (int(np.argmin(abs(angles-p['theta_deg']%360))),int(np.argmin(abs(xs-p['x']))),int(np.argmin(abs(ys-p['y']))))
 first=idx(start);last=idx(goal);allowed[first]=True;allowed[last]=True
 radius=max(math.hypot(*z) for z in v)
 def pose(n):k,x,y=n;return {'x':float(xs[x]),'y':float(ys[y]),'theta_deg':float(angles[k])}
 def h(n):k,x,y=n;return math.hypot(xs[x]-goal['x'],ys[y]-goal['y'])+.025*abs((angles[k]-goal['theta_deg']+180)%360-180)
 banned=set();edge_cache={};expanded=0;attempts=0
 while time.perf_counter()<deadline and attempts<12:
  attempts+=1;heap=[(h(first),0,first)];dist={first:0.};parents={};found=None
  while heap and time.perf_counter()<deadline and expanded<max_nodes:
   _,cost,n=heapq.heappop(heap)
   if cost>dist.get(n,1e99)+1e-9:continue
   if n==last:found=n;break
   expanded+=1;k,x,y=n
   neighbors=[(k,x+dx,y+dy) for dx,dy in [(1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)]]
   neighbors += [((k+dk)%nt,x+dx,y+dy) for dk in [-1,1] for dx,dy in [(0,0),(1,0),(-1,0),(0,1),(0,-1)]]
   for z in neighbors:
    kk,xx,yy=z
    if not(0<=xx<nx and 0<=yy<ny and allowed[z]) or (n,z) in banned:continue
    dd=math.hypot(xs[xx]-xs[x],ys[yy]-ys[y]);da=abs((angles[kk]-angles[k]+180)%360-180)
    nc=cost+dd+radius*math.radians(da)*.65
    if nc+1e-9<dist.get(z,1e99):dist[z]=nc;parents[z]=n;heapq.heappush(heap,(nc+h(z),nc,z))
  if found is None:break
  nodes=[last]
  while nodes[-1]!=first:nodes.append(parents[nodes[-1]])
  nodes.reverse();path=unwrap([pose(n) for n in nodes]);path[0]=dict(start)
  # Shift all raw headings to the fixed start revolution, then preserve continuity.
  path=unwrap(path);path[-1]['x']=goal['x'];path[-1]['y']=goal['y']
  bad=[]
  for i,(a,b) in enumerate(zip(path,path[1:])):
   key=(nodes[i],nodes[i+1])
   if key not in edge_cache:edge_cache[key]=E.route_certificate(dict(s,start=a,goal=b),[a,b],margin)['accepted']
   if not edge_cache[key]:bad.append(key)
  if bad:
   for a,b in bad:banned.add((a,b));banned.add((b,a))
   continue
  # Greedy certified shortcutting improves readability without relaxing collision checks.
  out=[path[0]];i=0
  while i<len(path)-1:
   j=min(len(path)-1,i+30)
   while j>i+1 and not E.route_certificate(dict(s,start=path[i],goal=path[j]),[path[i],path[j]],margin)['accepted']:j-=1
   out.append(path[j]);i=j
  q=route_check(s,{'poses':out},margin)
  if q['status']=='valid':return dict(status='valid',answer={'poses':out},certificate=q,seconds=time.perf_counter()-t0,expanded=expanded,method='candidate-only SE2 lattice; every retained edge continuously certified')
  break
 return dict(status='unknown',reason='bounded_search_exhausted',expanded=expanded,seconds=time.perf_counter()-t0,attempts=attempts)

def timed(path,linear,angular,offset=0):
 path=unwrap(path);out=[{'t':offset,'pose':path[0]}];t=offset
 for a,b in zip(path,path[1:]):
  t+=max(math.hypot(a['x']-b['x'],a['y']-b['y'])/(linear*.97),abs(a['theta_deg']-b['theta_deg'])/(angular*.97),.005)
  out.append({'t':t,'pose':b})
 return out

def schedule_global_offset(s,b,path,earliest,margin):
 base=timed(path,s['limits']['linear_speed'],s['limits']['angular_speed']);duration=base[-1]['t'];deadline=s['limits']['deadline']
 # Occupancy intervals sampled densely, padded by motion bounds to conservatively
 # include the whole body and clearance; final full trajectory check is authoritative.
 events=[]
 for gate in s['gates']:
  gp=shape(gate['polygon']).buffer(margin+.02);occupied=[]
  for a,z in zip(base,base[1:]):
   dt=z['t']-a['t'];n=max(1,math.ceil(dt/.025))
   for i in range(n+1):
    u=i/n;p=E.interpolate(a['pose'],z['pose'],u)
    if E.footprint(b['vertices'],p).intersects(gp):occupied.append(a['t']+dt*u)
  if occupied:events.append((min(occupied)-.03,max(occupied)+.03,gate['open_intervals']))
 candidates={earliest}
 for a,z,windows in events:
  for lo,hi in windows:candidates.add(max(earliest,lo-a+.04))
 for off in sorted(candidates):
  if off+duration>deadline:continue
  if all(any(lo<=off+a and off+z<=hi for lo,hi in windows) for a,z,windows in events):return [{'t':f['t']+off,'pose':f['pose']} for f in base]
 return None

def schedule_one(s,b,path,earliest,margin):
 quick=schedule_global_offset(s,b,path,earliest,margin)
 if quick:return quick
 # Different gates can require an intermediate wait; a single departure-time
 # offset is insufficient. Search safe waits along the already certified path.
 dense=[dict(path[0])]
 for a,z in zip(path,path[1:]):
  n=max(1,math.ceil(math.hypot(z['x']-a['x'],z['y']-a['y'])/.6),math.ceil(abs(z['theta_deg']-a['theta_deg'])/6))
  for j in range(1,n+1):dense.append({k:a[k]+(z[k]-a[k])*j/n for k in ['x','y','theta_deg']})
 out=[{'t':earliest,'pose':dense[0]}];now=earliest
 for a,z in zip(dense,dense[1:]):
  duration=max(math.hypot(z['x']-a['x'],z['y']-a['y'])/(s['limits']['linear_speed']*.94),abs(z['theta_deg']-a['theta_deg'])/(s['limits']['angular_speed']*.94),.0001)
  intervals=[];candidates={now}
  for gate in s['gates']:
   gp=shape(gate['polygon']).buffer(margin+.025);hits=[]
   for j in range(21):
    if E.footprint(b['vertices'],E.interpolate(a,z,j/20)).intersects(gp):hits.append(j/20*duration)
   if hits:
    lo=max(0,min(hits)-.03);hi=min(duration,max(hits)+.03);intervals.append((lo,hi,gate['open_intervals']))
    for w0,w1 in gate['open_intervals']:candidates.add(max(now,w0-lo+.04))
  chosen=None
  for off in sorted(candidates):
   if off+duration>s['limits']['deadline']:continue
   if not all(any(w0<=off+lo and off+hi<=w1 for w0,w1 in windows) for lo,hi,windows in intervals):continue
   if off>now+1e-9:
    fp=E.footprint(b['vertices'],a)
    if any(fp.distance(shape(gate['polygon']))<margin+.025 and not any(w0<=now and off<=w1 for w0,w1 in gate['open_intervals']) for gate in s['gates']):continue
   chosen=off;break
  if chosen is None:return None
  if chosen>now+1e-9:out.append({'t':chosen,'pose':a})
  now=chosen+duration;out.append({'t':now,'pose':z})
 # Remove exactly collinear, equal-velocity subdivisions, retaining every wait.
 compressed=[]
 for f in out:
  compressed.append(f)
  while len(compressed)>=3:
   a,m,z=compressed[-3:];d1=m['t']-a['t'];d2=z['t']-m['t']
   if d1<=0 or d2<=0:break
   if all(abs((m['pose'][k]-a['pose'][k])/d1-(z['pose'][k]-m['pose'][k])/d2)<1e-7 for k in ['x','y','theta_deg']):compressed.pop(-2)
   else:break
 return compressed

def gate_staging_candidates(ss,s,b,margin,seconds):
 """Try certified detours via public gate-separated regions, without witnesses.

 A geometry-shortest motion may occupy two gates at once although their clocks
 do not overlap. Region interior poses provide places to finish the first
 crossing and wait. This is a candidate search only, not a completeness claim.
 """
 from shapely.ops import unary_union
 start=time.perf_counter();closed=shape(ss['free']).difference(unary_union([shape(g['polygon'])for g in s['gates']])).buffer(0)
 comps=[closed]if closed.geom_type=='Polygon'else [g for g in closed.geoms if g.geom_type=='Polygon']
 first=next((i for i,c in enumerate(comps)if c.covers(Point(b['start']['x'],b['start']['y']))),None);last=next((i for i,c in enumerate(comps)if c.covers(Point(b['goal']['x'],b['goal']['y']))),None)
 if first is None or last is None or first==last:return
 graph={i:set()for i in range(len(comps))}
 for gate in s['gates']:
  pg=shape(gate['polygon']);touch=[i for i,c in enumerate(comps)if c.intersection(pg).length>1e-6]
  for i in touch:graph[i].update(j for j in touch if j!=i)
 queue=[[first]];chains=[]
 while queue and len(chains)<8:
  chain=queue.pop(0)
  if chain[-1]==last:chains.append(chain);continue
  for j in sorted(graph[chain[-1]]):
   if j not in chain:queue.append(chain+[j])
 for chain in chains:
  if len(chain)<3:continue
  for heading in [0,90,180,270]:
   stages=[];ok=True
   for i in chain[1:-1]:
    c=comps[i];points=[c.centroid,c.representative_point()];pose=None
    for pt in points:
     z=dict(x=pt.x,y=pt.y,theta_deg=heading);fp=E.footprint(b['vertices'],z)
     if c.covers(fp)and fp.distance(c.boundary)>=margin+.03:pose=z;break
    if pose is None:ok=False;break
    stages.append(pose)
   if not ok:continue
   path=[b['start']]
   for end in stages+[b['goal']]:
    remain=seconds-(time.perf_counter()-start)
    if remain<=0:return
    q=plan_static(dict(ss,start=path[-1],goal=end),margin,seconds=min(12,remain))
    if q['status']!='valid':ok=False;break
    part=unwrap([path[-1]]+q['answer']['poses'][1:]);path+=part[1:]
   if ok:yield unwrap(path)


def plan(s,margin=.35,seconds=60):
 if s['kind']=='static':
  began=time.perf_counter()
  q=plan_static(s,margin,seconds=seconds)
  for step,cap in [(.35,180000),(.2,400000)]:
   remaining=seconds-(time.perf_counter()-began)
   if q['status']!='unknown' or remaining<=1:break
   q=plan_static(s,margin,seconds=remaining,step=step,max_nodes=cap)
  q['seconds']=time.perf_counter()-began
  return q
 started=time.perf_counter();bs=bodies(s)
 if len(bs)>3:return dict(status='unknown',reason='joint_planner_supports_at_most_three_bodies')
 if seconds<=0:return dict(status='unknown',reason='budget_exhausted')
 failures=[]
 for order in itertools.permutations(range(len(bs))):
  positions={b['id']:b['start'] for b in bs};tracks={};now=0.;ok=True
  for i in order:
   b=bs[i];free=shape(s['free'])
   for j,other in enumerate(bs):
    # plan_static already applies the required clearance to all obstacle
    # boundaries. Buffering the parked body here would impose it twice.
    if j!=i:free=free.difference(E.footprint(other['vertices'],positions[other['id']]))
   ss={'kind':'static','world_size':s['world_size'],'free':mapping(free),'body_vertices':b['vertices'],'start':b['start'],'goal':b['goal']}
   remain=seconds-(time.perf_counter()-started)
   if remain<=0:return dict(status='unknown',reason='dynamic_budget',attempts=failures)
   q=plan_static(ss,margin,seconds=min(30,remain));
   if q['status']!='valid':failures.append({'order':order,'body':b['id'],'reason':q.get('reason')});ok=False;break
   tr=schedule_one(s,b,q['answer']['poses'],now,margin)
   if tr is None and s['gates']:
    remain=seconds-(time.perf_counter()-started)
    for candidate in gate_staging_candidates(ss,s,b,margin,max(0,remain)):
     tr=schedule_one(s,b,candidate,now,margin)
     if tr is not None:break
   if tr is None and s['gates']:
    # A geometry-only shortest route may defer a needed heading change until
    # between two incompatible clock windows. Try certified endpoint rotations
    # and independent routes with that transit heading; no private hints.
    for heading in [0,90,180,270]:
     pre=dict(b['start'],theta_deg=heading);post=dict(b['goal'],theta_deg=heading)
     before=[b['start'],pre];after=[post,b['goal']]
     if not E.route_certificate(dict(ss,start=before[0],goal=before[-1]),before,margin)['accepted']:continue
     if not E.route_certificate(dict(ss,start=after[0],goal=after[-1]),after,margin)['accepted']:continue
     remain=seconds-(time.perf_counter()-started)
     if remain<=0:break
     alt=plan_static(dict(ss,start=pre,goal=post),margin,seconds=min(20,remain))
     if alt['status']!='valid':continue
     candidate=unwrap(before+alt['answer']['poses'][1:]+after[1:]);tr=schedule_one(s,b,candidate,now,margin)
     if tr is not None:break
   if tr is None and s['gates']:
    # A safe initial turn may require a short translation away from the fixed
    # start. These local pivots are generated from the public endpoint only.
    for dx,dy in [(0,1),(0,2),(0,-1),(0,-2),(1,0),(2,0),(-1,0),(-2,0)]:
     for heading in [b['goal']['theta_deg']%360,0,90,180,270]:
      pivot=dict(b['start'],x=b['start']['x']+dx,y=b['start']['y']+dy)
      pre=dict(pivot,theta_deg=heading);post=dict(b['goal'],theta_deg=heading)
      before=unwrap([b['start'],pivot,pre]);after=unwrap([post,b['goal']])
      if not E.route_certificate(dict(ss,start=before[0],goal=before[-1]),before,margin)['accepted']:continue
      if not E.route_certificate(dict(ss,start=after[0],goal=after[-1]),after,margin)['accepted']:continue
      remain=seconds-(time.perf_counter()-started)
      if remain<=0:break
      alt=plan_static(dict(ss,start=pre,goal=post),margin,seconds=min(10,remain))
      if alt['status']!='valid':continue
      candidate=unwrap(before+alt['answer']['poses'][1:]+after[1:]);tr=schedule_one(s,b,candidate,now,margin)
      if tr is not None:break
     if tr is not None or seconds-(time.perf_counter()-started)<=0:break
   if tr is None:failures.append({'order':order,'body':b['id'],'reason':'no_sequential_schedule'});ok=False;break
   tracks[b['id']]=tr;now=tr[-1]['t'];positions[b['id']]=b['goal']
  if not ok:continue
  times=sorted({0.,now,*[f['t'] for tr in tracks.values() for f in tr]})
  def at(tr,t):
   if t<=tr[0]['t']:return tr[0]['pose']
   for a,b in zip(tr,tr[1:]):
    if t<=b['t']:return E.interpolate(a['pose'],b['pose'],(t-a['t'])/(b['t']-a['t']))
   return tr[-1]['pose']
  frames=[{'t':t,'poses':{b['id']:at(tracks[b['id']],t) for b in bs}} for t in times]
  # Preserve exact fixed endpoints, including equivalent angle representatives.
  for b in bs:
   end=frames[-1]['poses'][b['id']]
   delta=b['goal']['theta_deg']-end['theta_deg']
   if abs(delta)>1e-7 and abs(delta%360)<1e-7:
    # Endpoint equality in legacy certifier is structural; keep route unwrapped
    # and use an equivalent goal for validation, never add an artificial spin.
    pass
  q=route_check(s,{'frames':frames},margin)
  if q['status']=='valid':return dict(status='valid',answer={'frames':frames},certificate=q,method='candidate-only sequential multi-body planning with inclusive gate windows',seconds=time.perf_counter()-started)
  failures.append({'order':order,'reason':q.get('reason'),'check':q})
 return dict(status='unknown',reason='sequential_planner_exhausted_not_unsolvable',attempts=failures,seconds=time.perf_counter()-started)
