# SPDX-License-Identifier: Apache-2.0
"""Score SofaSpace development predictions without downloading anything.
Run 'python evaluate.py --help' for filters, input formats and reporting.
"""
from __future__ import annotations
from pathlib import Path
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
import argparse, json, math, os, sys, zipfile, re, time, functools

for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var]='1'
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'_core'))
import common as cm, score, public_search, dev_predicates

import joint_motion
__version__ = '1.0.0'
VIEWS=('S','GP')
METRICS={'S':['SSR','SFS','ME'],'GP':['JSR','FLSR']}
MAX_BYTES=2_000_000

def guard(ok,msg):
    if not ok: raise ValueError(msg)

def parse(data):
    def unique(pairs):
        out={}
        for key,value in pairs:
            guard(key not in out,'duplicate JSON key')
            out[key]=value
        return out
    def number(s):
        x=float(s)
        guard(math.isfinite(x),'nonfinite number')
        return x
    return json.loads(data.decode('utf-8-sig'),object_pairs_hook=unique,parse_float=number,parse_constant=number)

@functools.lru_cache(None)
def specs(view):
    return cm.load(ROOT/'specs'/(view+'.json'))

def files(path,only):
    """Read entries in place. Refuse duplicate, nested archive or unrecognized paths."""
    data={}
    def add(name,size,read):
        m=re.fullmatch(r'(?:(S|GP)/)?(SS3K-DV[0-9]{4})\.(?:txt|json)',name)
        guard(m is not None,'Unexpected submission path: '+name)
        v,i=m.groups();v=v or only
        guard(v is not None,'Flat files require --view S or --view GP')
        if only and only!=v: return
        guard(i in specs(v),'Not a development ID: '+i)
        guard((v,i) not in data,'Duplicate prediction: '+name)
        guard(size<=MAX_BYTES,'Prediction exceeds 2 MB: '+name)
        data[v,i]=read()
    if path.is_dir():
        for f in path.rglob('*'):
            if f.is_file():
                guard(not f.is_symlink(),'Unexpected file link')
                add(f.relative_to(path).as_posix(),f.stat().st_size,f.read_bytes)
    else:
        with zipfile.ZipFile(path) as z:
            for f in z.infolist():
                if not f.is_dir(): add(f.filename,f.file_size,lambda:z.read(f))
    guard(bool(data),'No matching development files were found')
    return data

def is_number(x):
    return type(x) in (int,float) and math.isfinite(x)

def motion(s,a,limit):
    key='poses' if s['kind']=='static' else 'frames'
    guard(type(a)==dict and set(a)=={key},'expected '+key)
    seq=a[key]
    guard(type(seq)==list and 2<=len(seq)<=limit,'invalid motion length')
    bodies=cm.bodies(s)
    def check_pose(p):
        guard(type(p)==dict,'expected a pose object')
        cm.world_pose(p)
        guard(abs(p['theta_deg'])<=1440 and max(abs(p['x']),abs(p['y']))<=250,'development numeric safety bounds')
    if key=='poses':
        for p in seq: check_pose(p)
        return [(bodies[0],seq)]
    for f in seq:
        guard(type(f)==dict and set(f)=={'t','poses'} and is_number(f['t']),'bad frame or time')
        guard(type(f['poses'])==dict and set(f['poses'])=={b['id'] for b in bodies},'all body IDs required')
        for p in f['poses'].values(): check_pose(p)
    return [(b,[f['poses'][b['id']] for f in seq]) for b in bodies]

def check_geo(g):
    guard(type(g)==dict and set(g)=={'type','coordinates'} and g['type'] in ('Polygon','MultiPolygon'),'expected GeoJSON polygon')
    shapes=g['coordinates'] if g['type']=='MultiPolygon' else [g['coordinates']]
    guard(type(shapes)==list and len(shapes)>0,'missing polygons')
    for poly in shapes:
        guard(type(poly)==list and poly,'missing polygon rings')
        for ring in poly:
            guard(type(ring)==list and len(ring)>=4 and ring[0]==ring[-1],'closed rings required')
            for pt in ring:
                guard(type(pt)==list and len(pt)==2 and all(is_number(v) for v in pt),'invalid XY point')

def plan_score(spec,a):
    from planning import compute
    if not spec.get("hard"):motion(spec["scene"],a,64)
    return compute(spec,a)

def joint_score(spec,a,budget):
    guard(type(a)==dict and set(a)=={'layout','answer'},'expected exactly layout and answer')
    fixed=spec['fixed'];layout=a['layout']
    guard(type(layout)==dict and set(layout)=={'free','gates'} and type(layout['gates'])==list,'invalid layout fields')
    check_geo(layout['free'])
    for g in layout['gates']:
        check_geo(g['polygon'])
        guard(type(g['open_intervals'])==list and all(type(z)==list and len(z)==2 and all(is_number(n) for n in z) for z in g['open_intervals']),'invalid schedule')
    motion(fixed,a['answer'],5000)
    return joint_motion.judge(spec,a,budget)

def run_one(job):
    v,i,raw,budget=job
    row=dict(view=v,id=i,**{m:0. for m in METRICS[v]})
    if raw is None: return dict(row,status='missing')
    try:
        answer=parse(raw)
        if v=='S': row.update(plan_score(specs(v)[i],answer))
        else: row.update(joint_score(specs(v)[i],answer,budget))
    except (ValueError,TypeError,OverflowError,KeyError,IndexError,RecursionError) as e:
        row.update(status='format_error',reason=str(e)[:180])
    except Exception as e:
        row.update(status='evaluator_error',reason=type(e).__name__+': '+str(e)[:180])
    return row

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--version', action='version', version='SofaSpace DevKit '+__version__)
    ap.add_argument('submission',type=Path,help='ZIP or directory containing S/<id>.txt and/or GP/<id>.txt')
    ap.add_argument('--view',choices=VIEWS,help='single view; flat filenames also accepted')
    ap.add_argument('--ids',nargs='+',help='diagnose selected development IDs (no full score)')
    ap.add_argument('--workers',type=int,default=1,help='parallel processes, default 1')
    ap.add_argument('--budget',type=float,default=300,help='soft planning budget per GP case, in seconds')
    ap.add_argument('--output',type=Path,default=Path('dev_scores.json'))
    args=ap.parse_args()
    if not 1<=args.workers<=16 or not 0<args.budget<=3600:ap.error('use 1..16 workers and a 0..3600 s budget')
    if args.output.resolve()==args.submission.resolve() or args.submission.resolve() in args.output.resolve().parents:
        ap.error('save the report outside the submission')
    vs=(args.view,) if args.view else VIEWS
    try:
        data=files(args.submission,args.view)
        ids=sorted(set(args.ids) if args.ids else specs(vs[0]))
        guard(all(i in specs(v) for i in ids for v in vs),'unknown dev ID')
    except (ValueError,OSError,zipfile.BadZipFile) as e:ap.error(str(e))
    jobs=[(v,i,data.get((v,i)),args.budget) for i in ids for v in vs]
    start=time.monotonic();rows=[]
    with ProcessPoolExecutor(args.workers) if args.workers>1 else __import__('contextlib').nullcontext() as pool:
        results=pool.map(run_one,jobs) if pool else map(run_one,jobs)
        for n,row in enumerate(results,1):
            rows.append(row)
            if len(jobs)<12 or n%10==0: print(f'{n}/{len(jobs)} checked',file=sys.stderr,flush=True)
    scores={};summary={}
    for v in vs:
        rs=[r for r in rows if r['view']==v]
        summary[v]={k:sum(r['status']==k for r in rs) for k in sorted({r['status'] for r in rs})}
        for m in METRICS[v]: scores[m]=sum(r[m] for r in rs)/len(rs)
    if 'S' in vs:scores['S']=.85*scores['SSR']+.10*scores['SFS']+.05*scores['ME']
    if 'GP' in vs:scores['GP']=.90*scores['JSR']+.10*scores['FLSR']
    if not args.ids and len(vs)==2:scores['overall']=.75*scores['S']+.25*scores['GP']
    bad=any(r['status']=='evaluator_error' or r.get('pending',False) for r in rows)
    report=dict(version=__version__,scope='diagnostic' if args.ids else 'development',
        seconds=round(time.monotonic()-start,3),budget=args.budget,counts=summary,
        scores=None if bad else scores,results=rows)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps(dict(counts=summary,scores=report['scores'],output=str(args.output))))
    if bad:raise SystemExit('Evaluation error. Inspect the report before using scores.')

if __name__=='__main__':main()
