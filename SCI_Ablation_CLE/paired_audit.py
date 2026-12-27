from pathlib import Path
import numpy as np, csv
from scipy.special import softmax
from audit.epic_calibration import fit
R=Path('SCI_Ablation_CLE')
O=R/'supplement'
data=[]; disagreements=[]
for seed in range(42,47):
 f=R/'formal'/'seeds'/f'seed{seed}'
 a=np.load(f/'predictions.npz')
 y=a['test_labels']
 paths=a['test_paths']
 _,b,c,d,_,_,_,h=a['test_probabilities']
 raw=np.load(R/'formal'/'cache'/str(seed)/'test.npz')
 assert np.array_equal(paths,raw['paths']) and np.array_equal(y,raw['labels'])
 x=raw['mean'].astype(float)
 heads=[];dis=[]
 for tag,expected in zip(('0','3.2'),(c,d)):
  head=np.load(f/f'heads/mean_eta{tag}.npz')
  def infer(z):
   u=np.clip((z-head['center'])/head['scale'],-9,9)/np.sqrt(1136)
   return softmax(u@head['weights']+head['bias'],axis=-1)
  assert np.max(abs(infer(x.mean(1))-expected))<1e-9
  p=infer(x)
  heads.append(p[:,0])
  dis.append(np.ptp(p.argmax(2),axis=1)>0)
 t=fit(a['val_probabilities'][3],a['val_labels'],np.ones(427),'flat',.22,0.,.04)
 calibrated=softmax(np.exp(t[0])*np.log(d.clip(1e-12))+np.r_[0.,t[1:]],axis=1)
 data.append(np.stack([*heads,c,d,calibrated,h,b]))
 disagreements.append(dis)
P=np.stack(data)
Q=P.argmax(-1)
rng=np.random.default_rng(20261227)
w=np.zeros((10001,len(y)))
w[0]=1
for k in range(3):
 ix=np.where(y==k)[0]
 w[1:,ix]=rng.multinomial(len(ix),np.ones(len(ix))/len(ix),size=10000)
def aggregate(m):
 return (w@m.reshape(-1,len(y)).T.astype(float)).reshape(len(w),5,-1)
f1=sum(2*aggregate((Q==k)&(y==k))/(aggregate(Q==k)+(y==k).sum()) for k in range(3))/3
diss=aggregate(np.array(disagreements))/len(y)
brier=aggregate(((P-np.eye(3)[y])**2).sum(-1))/len(y)
recall=aggregate((Q==1)&(y==1))/(y==1).sum()
with (O/'paired_ci.csv').open('w') as stream:
 out=csv.writer(stream)
 out.writerow(['comparison','mean','lo95','hi95','s42','s43','s44','s45','s46'])
 for tag,m,i,j,scale in [('native_F1_pp',f1,1,0,100),('d4_F1_pp',f1,3,2,100),('disagreement_pp',diss,1,0,100),('native_malignant_recall_pp',recall,1,0,100),('d4_malignant_recall_pp',recall,3,2,100),('calD_minus_D_F1_pp',f1,4,3,100),('H_minus_calD_F1_pp',f1,5,4,100),('H_minus_calD_Brier',brier,5,4,1),('calD_minus_D_Brier',brier,4,3,1),('H_minus_B_F1_pp',f1,5,6,100)]:
  v=(m[:,:,i]-m[:,:,j])*scale
  vals=[v[0].mean(),*np.quantile(v[1:].mean(1),[.025,.975]),*v[0]]
  print(tag,np.round(vals,5))
  out.writerow([tag,*vals])

names=['native_eta0','native_eta3.2','C','D','D_cal','H','B']
with (O/'audit_summary.csv').open('w') as stream:
 out=csv.writer(stream)
 out.writerow(['method','metric','mean','sample_sd','s42','s43','s44','s45','s46'])
 for i,name in enumerate(names):
  v={'macro_f1':f1[0,:,i],'accuracy':(Q[:,i]==y).mean(1),'malignant_recall':recall[0,:,i],'NLL':-np.log(P[:,i,np.arange(len(y)),y].clip(1e-12)).mean(1),'Brier':brier[0,:,i]}
  if i<2:v['disagreement']=diss[0,:,i]
  print(name,[(k,round(float(z.mean()),6)) for k,z in v.items()])
  for k,z in v.items():out.writerow([name,k,z.mean(),z.std(ddof=1),*z])
with (O/'confusion.csv').open('w') as stream:
 out=csv.writer(stream)
 out.writerow(['method','seed','true','as_benign','as_malignant','as_normal'])
 for i,name in enumerate(names):
  counts=np.array([np.bincount(3*y+q,minlength=9).reshape(3,3) for q in Q[:,i]])
  print(name,counts.sum(0).tolist())
  for s,m in enumerate(counts,42):
   for k,row in enumerate(m):out.writerow([name,s,k,*row])

mapping={'eta0_native':0,'eta3.2_native':1,'C':2,'D':3,'eta3.2_d4_calibrated':4,'H':5}
seen=set()
ix={p:i for i,p in enumerate(paths)}
with (O/'test_probabilities.csv').open() as f:
 for r in csv.DictReader(f):
  k=(int(r['seed'])-42,mapping[r['config']],ix[r['path']])
  assert k not in seen and int(r['target'])==y[k[2]] and int(r['prediction'])==Q[k]
  seen.add(k)
  assert abs(P[k]-[float(r['prob_'+str(c)]) for c in range(3)]).max()<1e-8
assert len(seen)==5*6*576
print('Verified',len(seen),'per-image probability rows.')

with (O/'disagreement.csv').open() as f:
 rows=list(csv.DictReader(f))
 assert len(rows)==2880
 for r in rows:
  for j,tag in enumerate(('eta0_disagreement','eta3.2_disagreement')):
   assert int(r[tag])==disagreements[int(r['seed'])-42][j][ix[r['path']]]
print('Verified 2880 paired within-head disagreement records.')
