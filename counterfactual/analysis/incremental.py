"""E09b/c scoring. Run via python -m counterfactual.analysis.landscape full."""
import numpy as np


def signals(frame, step):
    i = frame["slots"].index(frame["i"])
    def local(m):
        values = frame[m]
        flip = values["flips"][i]
        return [values[k][i] for k in ("confidence","margin","entropy")] + [
            int(flip is None), int(flip or 0)]
    b = [step,len(frame["slots"]),frame["i"]%16] + local("b")
    extra = local("a") + [frame["jsd"][i], int(frame["kind"]!="D0"),
                          int(frame["a"]["ids"][i]!=frame["b"]["ids"][i]),
                          int(frame["i"] in map(int,frame["A"]))]
    return b, b+extra


def predict(x, y, ids):
    # Ridge on training-fold standardized features, with equal total weight per prompt.
    out = np.zeros(len(y))
    for fold in range(4):
        test = ids%4 == fold
        train = ~test
        if not test.any() or not train.any():
            raise ValueError("Missing prompt fold")
        w = 1/np.bincount(ids)[ids[train]]
        center = np.average(x[train],axis=0,weights=w)
        scale = np.sqrt(np.average((x[train]-center)**2,axis=0,weights=w))
        z = (x-center)/np.where(scale>1e-8,scale,1)
        intercept = np.average(y[train],weights=w)
        design = z[train].T*w
        coef = np.linalg.solve(design@z[train]+np.eye(x.shape[1]),design@(y[train]-intercept))
        out[test] = np.clip(intercept+z[test]@coef,-1,1)
    return out


def incremental(batch):
    events = [(r,t) for r in batch for t in r["trials"]]
    ids = np.array([r["index"] for r,t in events])
    y = np.array([t["grades"]["delay"]-r["base_grade"] for r,t in events])
    counts = {name:len(set(ids[y==v])) for name,v in (("fixed_prompts",1),("broken_prompts",-1))}
    if min(counts.values()) < 5:
        return dict(**counts,status="insufficient independent flips")
    features = [signals(r["frames"][t["step"]],t["step"]) for r,t in events]
    b, ab = [predict(np.array(x),y,ids) for x in zip(*features)]
    def average(v):
        return np.array([v[ids==i].mean() for i in np.unique(ids)])
    gain = average((b-y)**2-(ab-y)**2)
    return dict(**counts,status="exploratory",mse_gain=gain.mean(),
                mse_no_change=average(y**2).mean(),mse_b=average((b-y)**2).mean(),
                mse_ab=average((ab-y)**2).mean(),
                net_b_pp=100*average(y*(b>0)).mean(),net_ab_pp=100*average(y*(ab>0)).mean(),
                fold_mse_gains=[gain[np.unique(ids)%4==j].mean() for j in range(4)])
