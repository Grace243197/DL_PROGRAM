"""Single-window FP32 inference, excluding decoding and landmark extraction."""
from metrics import OUT,ROOT,CKPT,w
from signals import design
import joblib,time,torch,numpy as np,pandas as pd


def bench(name,fn,gpu=False,params=None):
    for i in range(5):
        fn(i)
    if gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    times=[]
    for i in range(27):
        start=time.perf_counter()
        fn(i)
        if gpu:
            torch.cuda.synchronize()
        times.append(1000*(time.perf_counter()-start))
    return dict(model=name,device=torch.cuda.get_device_name() if gpu else 'cpu',params=params,
                mean_ms=np.mean(times),p95_ms=np.percentile(times,95),windows_s=1000/np.mean(times),
                peak_mib=torch.cuda.max_memory_allocated()/2**20 if gpu else None)


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    data=pd.read_csv(ROOT/'features/windows.csv')
    groups=[g.iloc[:12] for _,g in data[data.split=='test'].groupby('video_key')]
    rows=[]
    rf,ext=[joblib.load(ROOT/f'v3/{k}.joblib') for k in ('rf','multi')]
    rf.n_jobs=ext.n_jobs=1
    raw=[g.loc[:,'detection_failure_rate':].to_numpy() for g in groups]
    rows.append(bench('rf',lambda i:rf.predict_proba(raw[i][-1:])))
    def blend(i):
        _,x,idx=design(groups[i])
        probs=rf.predict_proba(raw[i])
        return (probs[idx[-1][idx[-1]>=0]].mean(0)+ext.predict_proba(x[-1:])[0])/2
    rows.append(bench('blend',blend))
    device='cuda'
    enc=w.backbone(device)
    samples=[w.read_window(ROOT/g.npz_path.iloc[-1]) for g in groups]
    for cell,(_,use) in w.CELLS.items():
        net,norm,cfg,_=w.head(CKPT,cell,42,device)
        batches=[w.tensors(*a,norm,cfg,use,'cpu') for a in samples]
        def infer(i):
            batch=tuple(t.to(device) if t is not None else None for t in batches[i])
            return w.predict(net,enc,batch).cpu()
        params=sum(p.numel() for m in [enc,net] for p in m.parameters())
        rows.append(bench(cell,infer,True,params))
        del net
    pd.DataFrame(rows).to_csv(OUT/'bench.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=='__main__':
    main()
