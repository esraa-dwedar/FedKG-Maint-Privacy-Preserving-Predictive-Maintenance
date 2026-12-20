import sys, time, os
R="/home/claude/esraa-dwedar/fedkg-maint-privacy-preserving-predictive-maintenance/fedkg_maint"
sys.path.insert(0,R); os.chdir(R)
import torch
torch.set_num_threads(2)
from fedkg.data_azure import build_azure
from fedkg.models import ClfTask
from fedkg.fl import run_method
cl, held = build_azure(use_kg=True)
print([ (c.name, len(c.Xtr), float(c.ytr.max(1).values.mean())) for c in cl])
base=dict(rounds=20, local_steps=30, eval_every=20)
def go(tag, cfg, dp):
    t=time.time(); r=run_method("fedavg", cl, held, ClfTask(), {**base,**cfg}, 0, dp=dp, mia=False)
    print(tag, {k:v for k,v in r.items() if k in("held","held_out","final")} or list(r.keys()), round(time.time()-t))
    sys.stdout.flush(); return r
r=go("nodp",{},None); print(list(r.keys())); print(r.get("held_final") or r.get("held"))
print("nodp heldout", r["heldout"])

for sg,clip,lr in [(0.0,1.0,3e-3),(0.0,0.1,3e-3),(0.1,1.0,3e-3)]:
    r=go(f"sg{sg} clip{clip}",dict(bs=128,lr=lr),dict(sigma=sg,clip=clip))
    print("   heldout",r["heldout"]); sys.stdout.flush()
