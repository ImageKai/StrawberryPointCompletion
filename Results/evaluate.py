"""Run with ~/anaconda3/envs/sam3/bin/python from the original workspace."""
import ast,csv,torch,yaml
from types import SimpleNamespace
from pathlib import Path
from scipy.spatial import ConvexHull,cKDTree
import numpy as np
from torch import nn
out=Path(__file__).resolve().parent
root=out.parent
r=root/'PC_release'
torch.set_num_threads(4)
torch.manual_seed(0)
def load(m):
    # Use original layers and forward methods, dropping CUDA-only training dependencies.
    src=(root/'PoinTr-master' if m=='PCN' else root.parent/'Partial2Complete')/'models'/(m+'.py')
    tree=ast.parse(src.read_text().replace('.cuda()',''))
    tree.body=[c for c in tree.body if isinstance(c,ast.ClassDef) and c.name in (m,'Encoder','Decoder')]
    for c in tree.body:
        c.decorator_list=[]
        c.body=[f for f in c.body if isinstance(f,ast.FunctionDef) and f.name in ('__init__','forward')]
        init=c.body[0]
        init.body=[s for s in init.body if not any(token in ast.unparse(s) for token in ('self.group_divider','self.apply(','self._get_lossfnc','self.build_loss_func'))]
    ns={'torch':torch,'nn':nn}
    exec(compile(tree,str(src),'exec'),ns)
    net=ns[m](SimpleNamespace(**yaml.safe_load((r/m/'model.yaml').read_text())['model']))
    ck=torch.load(r/m/'weights.pth',weights_only=True,map_location='cpu')
    net.load_state_dict({k.removeprefix('module.'):v for k,v in ck['base_model'].items()},strict=True)
    print(m,'epoch',ck['epoch'],'strict load OK',flush=True)
    return net.eval()
def cloud(p):
    p=r/p
    a=np.load(p).astype('f') if p.suffix=='.npy' else np.frombuffer(p.read_bytes().split(b'DATA binary\n')[1],'<f4').reshape(-1,3).copy()
    assert a.shape==(2048,3) and np.isfinite(a).all()
    return a
def save(name,rows):
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
manifest=list(csv.DictReader((r/'manifest.csv').open()))
assert len(manifest)==len(set(i['model_id'] for i in manifest))==59
summary=[]
results=[]
with torch.inference_mode():
 for m,fmt in [('PCN','pcd'),('P2C','npy')]:
    net=load(m)
    (out/m).mkdir(exist_ok=True)
    rows=[]
    for i in manifest:
        mid=i['model_id']
        x,g=[cloud(i[k+'_'+fmt]) for k in ('partial','complete')]
        y=net(torch.from_numpy(x)[None])
        y=(y[-1] if m=='PCN' else y)[0].numpy()
        assert y.shape==(2048,3) and np.isfinite(y).all()
        with (out/m/(mid+'.ply')).open('wb') as f:
            f.write(b'ply\nformat binary_little_endian 1.0\nelement vertex 2048\nproperty float x\nproperty float y\nproperty float z\nend_header\n')
            f.write(y.astype('<f4').tobytes())
        a,b=cKDTree(g).query(y)[0],cKDTree(y).query(g)[0]
        p,q=(a<.01).mean(),(b<.01).mean()
        v,t=[ConvexHull(z).volume*1000 for z in (y,g)]
        rows.append(dict(model=m,model_id=mid,CDL1_x1000=500*(a.mean()+b.mean()),CDL2_x1000=1000*((a*a).mean()+(b*b).mean()),F_score=2*p*q/(p+q) if p+q else 0,GT_to_pred_squared_x10000=(b*b).mean()*10000,pred_ml=v,gt_ml=t,error_ml=v-t))
    results.extend(rows)
    e=np.array([j['error_ml'] for j in rows])
    t=np.array([j['gt_ml'] for j in rows])
    s=dict(model=m,count=len(rows),**{k:np.mean([j[k] for j in rows]) for k in list(rows[0])[2:6]},MAE_ml=abs(e).mean(),RMSE_ml=np.sqrt((e**2).mean()),MAPE_pct=100*abs(e/t).mean(),R2=1-e@e/np.sum((t-t.mean())**2))
    print(s,flush=True)
    summary.append(s)
save('per_fruit.csv',results)
save('summary.csv',summary)
