# SPDX-License-Identifier: Apache-2.0
import math
def require(test,msg):
 if not test:raise ValueError(msg)

def number(x):return type(x) in (int,float) and math.isfinite(x)

def pose(p):
 require(type(p)==dict and set(p)=={'x','y','theta_deg'} and all(number(a) for a in p.values()),'invalid pose')

def endpoint(p,r,static):
 dist=math.hypot(p['x']-r['x'],p['y']-r['y'])
 ang=abs((p['theta_deg']-r['theta_deg']+180)%360-180)
 require((max(dist,ang)<1e-7 if static else max(dist,ang)<=1e-7),'route_endpoints')

def validate(fixed,a):
 require(type(a)==dict and set(a)=={'layout','answer'},'exact layout/answer keys required')
 stat=fixed['kind']=='static'
 key='poses' if stat else 'frames'
 ans=a['answer']
 require(type(ans)==dict and set(ans)=={key},'expected one motion with '+key)
 seq=ans[key]
 require(type(seq)==list and 2<=len(seq)<=5000,'expected 2 to 5000 '+key)
 if stat:
  for p in seq:pose(p)
  endpoint(seq[0],fixed['start'],True);endpoint(seq[-1],fixed['goal'],True)
 else:
  ids={b['id']for b in fixed['bodies']}
  for j,x in enumerate(seq):
   require(type(x)==dict and set(x)=={'t','poses'} and number(x['t']),'invalid frame schema')
   require(type(x['poses'])==dict and set(x['poses'])==ids,'invalid body IDs')
   for p in x['poses'].values():pose(p)
   require(x['t']==0 if not j else x['t']>seq[j-1]['t'],'clock must start at zero and increase')
  for b in fixed['bodies']:
   endpoint(seq[0]['poses'][b['id']],b['start'],False);endpoint(seq[-1]['poses'][b['id']],b['goal'],False)

