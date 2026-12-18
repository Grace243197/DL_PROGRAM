"""Matched frame probes. BN running statistics stay fixed in both arms."""
import copy
import numpy as np
import pandas as pd
import torch
from torch import nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
from protocols import OUT, CACHE, load, score


class FrameProbe(nn.Module):
    def __init__(self, tune):
        super().__init__()
        self.block = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1).features[-1]
        self.block.requires_grad_(tune)
        self.head = nn.Sequential(nn.Dropout(.3), nn.Linear(576,3))

    def forward(self, maps, mask):
        with torch.autocast("cuda",enabled=maps.is_cuda,dtype=torch.float16):
            z = self.block(maps.flatten(0,1)).mean((2,3))
        z = z.float().reshape(*mask.shape,-1)
        return self.head((z*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True).clamp_min(1))


def main():
    d = load()
    np.testing.assert_array_equal(np.load(OUT/"paths.npy"),d.npz_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    maps = torch.from_numpy(np.load(OUT/"maps.npy",mmap_mode="c")).to(device)
    if device == "cpu":
        maps = maps.float()
    mask = torch.tensor(np.load(CACHE/"valid_mask.npy"),device=device)
    y = torch.tensor(d.label.to_numpy()//5,device=device,dtype=torch.long)
    tr,va,te = [torch.tensor(np.flatnonzero(d.split==s),device=device) for s in ("train","val","test")]
    rows, history = [], []
    preds = d.loc[d.split=="test",["cache_row","subject_id","label"]].copy()

    @torch.no_grad()
    def evaluate(model,idx):
        model.eval()
        pred = torch.cat([model(maps[b],mask[b]).argmax(1) for b in idx.split(64)])
        return score(y[idx].cpu().numpy()*5,pred.cpu().numpy()*5),pred.cpu().numpy()*5

    for seed in [42,43,44]:
        for tune in [False,True]:
            torch.manual_seed(seed)
            name = "last_block" if tune else "frozen"
            net = FrameProbe(tune).to(device)
            opt = torch.optim.AdamW([dict(params=net.head.parameters(),lr=.001),
                                     dict(params=net.block.parameters(),lr=.0001)],weight_decay=.01)
            best = -1
            for epoch in range(1,7):
                net.train()
                net.block.eval()
                order = tr[torch.randperm(len(tr),device=device)]
                for b in order.split(64):
                    opt.zero_grad(set_to_none=True)
                    loss = nn.functional.cross_entropy(net(maps[b],mask[b]),y[b])
                    loss.backward()
                    opt.step()
                metrics,_ = evaluate(net,va)
                history.append(dict(model=name,seed=seed,epoch=epoch,**metrics))
                if metrics["macro_f1"] > best:
                    best, chosen, state = metrics["macro_f1"],epoch,copy.deepcopy(net.state_dict())
            net.load_state_dict(state)
            torch.save(state,OUT/f"{name}_{seed}.pt")
            metrics,pred = evaluate(net,te)
            preds[f"{name}_{seed}"] = pred
            rows.append(dict(model=name,seed=seed,epoch=chosen,val_f1=best,**metrics))
            print(rows[-1],flush=True)
            pd.DataFrame(rows).to_csv(OUT/"visual.csv",index=False)
            pd.DataFrame(history).to_csv(OUT/"history.csv",index=False)
            preds.to_csv(OUT/"visual_predictions.csv",index=False)


if __name__ == "__main__":
    main()
