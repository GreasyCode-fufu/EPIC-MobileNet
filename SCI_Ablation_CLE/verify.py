import csv,json,numpy as np
from pathlib import Path
from SCI_Ablation_CLE import core
from audit.epic_protocol import CLASS_NAMES
F=Path('SCI_Ablation_CLE/formal')
def rows(p):
 with p.open() as f:return list(csv.DictReader(f))
summary=rows(F/'summary.csv')
methods=list(dict.fromkeys(r['method'] for r in summary))
assert len(methods)==8
scores=[]; audit=[]
for s in range(42,47):
 data=rows(F/f'seeds/seed{s}/predictions.csv')
 assert len(data)==8*(427+576)
 for split,n in [('test',576),('val',427)]:
  bank=np.load(F/f'cache/{s}/{split}.npz')
  for i,m in enumerate(methods):
   d=[r for r in data if r['split']==split and r['method']==m]
   assert len(d)==n and np.array_equal([r['path'] for r in d],bank['paths'])
   y=np.array([int(r['target']) for r in d]); pred=np.array([int(r['prediction']) for r in d])
   p=np.array([[float(r['prob_'+str(k)]) for k in range(3)] for r in d])
   assert np.array_equal(y,bank['labels']) and np.allclose(p.sum(1),1) and np.array_equal(p.argmax(1),pred) and p.min()>=0
   c=np.bincount(y*3+pred,minlength=9).reshape(3,3)
   f1=(2*c.diagonal()/(c.sum(0)+c.sum(1))).mean()
   assert abs(f1-float(next(r[f'seed{s}'] for r in summary if r['split']==split and r['method']==m and r['metric']=='macro_f1')))<1e-10
   if split!='test':continue
   scores.append([s,m,f1,(y==pred).mean(),c[1,1]/c[1].sum(),-np.log(p[np.arange(n),y]).mean(),((p-np.eye(3)[y])**2).sum(1).mean()])
   if s<=44 and i in (0,1,6,7):
    path={0:f'reference/{s}/test.csv',1:f'control_original8/seed{s}.csv',6:f'replayed_combo_orbit/seed{s}.csv',7:f'replayed_calibrated_combo/seed{s}.csv'}[i]
    old={r['image']:r for r in rows(Path('runs/epic')/path)}
    diff=sum(old[r['path']]['prediction']!=r['pred_name'] for r in d)
    delta=np.abs(p-np.array([[float(old[r['path']][k]) for k in CLASS_NAMES] for r in d])).max()
    audit.append([s,m,diff,delta])
 if s<=44:
  a=core._load_bank_folder(Path(f'runs/epic/orbit_bank/{s}'))
  for sp in a:
   b=np.load(F/f'cache/{s}/{sp}.npz')
   assert all(np.array_equal(a[sp][k],b[k]) for k in ('paths','labels'))
   diff=np.flatnonzero(np.logical_or.reduce([(a[sp][k]!=b[k]).any((1,2)) for k in ('mean','radial','original')]))
   print(s,sp,'changed indices',diff)
  z=core.fit_and_predict(a,core.load_protocol(),core._load_ops(False))
  print('old cache max adjustment diff',np.max(np.abs(z['calibration_adjustment']-json.loads(Path('experiment_data/followup/selected/recipe.json').read_text())['seeds'][str(s)]['adjustment'])))
for fname,header,vals in [('verified.csv',['seed','method','macro_f1','accuracy','malignant_recall','nll','brier'],scores),('historical.csv',['seed','method','changed_predictions','max_probability_delta'],audit)]:
 with (F/fname).open('w') as f:csv.writer(f).writerows([header]+vals)
print(audit)
for m in methods:
 v=np.array([r[2:] for r in scores if r[1]==m])
 print(m,*np.round(v.mean(0)*100,4),round(v[:,0].std(ddof=1)*100,4))

