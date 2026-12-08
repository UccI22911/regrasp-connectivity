from pathlib import Path
import pickle,json,hashlib
import numpy as np
import torch
from torch import nn
from sklearn.metrics import precision_score,recall_score,f1_score,roc_auc_score,average_precision_score,precision_recall_curve,auc
import argparse
parser=argparse.ArgumentParser();parser.add_argument('--workspace',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
P=args.workspace.resolve()/'wrs/HuGroup_Qin/Regrasp_generation_project';O=args.out;O.mkdir(parents=True,exist_ok=False)
torch.set_num_threads(4)
class Compat(pickle.Unpickler):
 def find_class(self,m,n):
  if m.startswith('numpy._core'):m='numpy.core'+m[len('numpy._core'):]
  return super().find_class(m,n)
class Net(nn.Module):
 def __init__(self,dim):
  super().__init__();ls=[]
  for _ in range(3):ls.extend([nn.Linear(dim,512),nn.SELU(),nn.Dropout(.1)]);dim=512
  ls.append(nn.Linear(512,1));self.model=nn.Sequential(*ls)
 def forward(self,x):return self.model(x)
rows=[]
for obj in ['bottle','mug','bunny_lowpoly','big_screwer','cracker_box','pitcher','chips_can','power_drill']:
 f=P/f'extra_experimenets/results/hardneg_data/{obj}_flat_n10000_g20_fps0_se2ik_nll.pickle'
 ck=P/f'model_checkpoint/best_energy_base_model_{obj}_nll_g20_fps0_se2ik_10000.pth'
 with f.open('rb') as q:d=Compat(q).load()
 c=torch.load(ck,map_location='cpu',weights_only=False);model=Net(d['features'].shape[-1]);model.load_state_dict(c['model_state_dict']);model.eval()
 n=len(d['labels']);nt=int(n*.7);nv=int(n*.1);ids=torch.randperm(n,generator=torch.Generator().manual_seed(42)).numpy()[nt+nv:]
 y=np.asarray(d['labels'])[ids].astype(int);x=np.asarray(d['features'])[ids];es=[]
 with torch.no_grad():
  for st in range(0,len(ids),4096):es.append(model(torch.from_numpy(x[st:st+4096]).float()).flatten().numpy())
 e=np.concatenate(es);h=float(c['optimal_threshold']);pred=e<h;pr,rr,_=precision_recall_curve(y,-e)
 row=dict(object=obj,n_test=len(y),threshold=h,precision=precision_score(y,pred),recall=recall_score(y,pred),f1=f1_score(y,pred),roc_auc=roc_auc_score(y,-e),average_precision=average_precision_score(y,-e),pr_auc=auc(rr,pr),split='torch-random-split-flat-records-70/10/20-seed42',checkpoint_sha256=hashlib.sha256(ck.read_bytes()).hexdigest())
 np.savez_compressed(O/(obj+'.npz'),energies=e,labels=y,record_ids=ids,threshold=h)
 rows.append(row);print(obj, {k:round(row[k],3) for k in ['threshold','precision','recall','f1','roc_auc','pr_auc','average_precision']},flush=True)
(O/'metrics.json').write_text(json.dumps(rows,indent=2))
