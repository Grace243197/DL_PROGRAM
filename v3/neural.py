"""Small multi-scale MLP with ordinal auxiliary loss and group-disjoint folds."""
import numpy as np
import torch
from torch import nn
import pandas as pd
from signals import HERE, design, load
from trees import partitions


def network(width):
    return nn.Sequential(nn.Linear(width,64),nn.LayerNorm(64),nn.SiLU(),nn.Dropout(.35),
                         nn.Linear(64,24),nn.SiLU(),nn.Linear(24,3))


def objective(logits,y):
    probs = logits.softmax(1)
    truth = nn.functional.one_hot(y,3).float()
    return nn.functional.cross_entropy(logits,y) + (probs.cumsum(1)[:,:2]-truth.cumsum(1)[:,:2]).square().mean()


def fit(x,y,tr,te,seed,save):
    torch.manual_seed(seed)
    center = x[tr].mean(0)
    scale = x[tr].std(0).clip(.00001)
    z = torch.from_numpy(((x-center)/scale).clip(-4,4)).float()
    net = network(z.shape[1])
    optimizer = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.02)
    for _ in range(10):
        for batch in torch.as_tensor(tr)[torch.randperm(len(tr))].split(256):
            optimizer.zero_grad()
            loss = objective(net(z[batch]),y[batch])
            loss.backward()
            optimizer.step()
    net.eval()
    if save:
        torch.save(dict(center=torch.tensor(center),scale=torch.tensor(scale),weights=net.state_dict()),
                   HERE/f"net_{seed}.pt")
    with torch.no_grad():
        return net(z[te]).softmax(1).numpy()


def main():
    torch.set_num_threads(2)
    d = load()
    _,x,_ = design(d)
    y = torch.tensor(d.label.to_numpy()//5,dtype=torch.long)
    for part,tr,te in partitions(d):
        result = pd.DataFrame({"row":te})
        for seed in (42,43,44):
            p = fit(x,y,tr,te,seed,part=="official")
            result[[f"net{seed}_{i}" for i in range(3)]] = p
        result.to_csv(HERE/f"nn_{part}.csv",index=False)
        print(part,flush=True)


if __name__=="__main__":
    main()
