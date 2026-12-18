"""Cache the input of the last MobileNet block and unaggregated poses."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
CACHE = ROOT / "features/mobilenet_v3_small_16x576"


def read(path):
    with np.load(ROOT / path) as f:
        return f["frames"], f["priors"][:, 2:], f["valid_mask"]


@torch.inference_mode()
def prepare():
    data = pd.read_csv(CACHE / "index.csv")
    mask = np.load(CACHE / "valid_mask.npy")
    assert np.array_equal(data.cache_row, np.arange(len(data)))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1).features.eval().to(device)
    mean, std = [torch.tensor(a, device=device) for a in
                 ([.485, .456, .406], [.229, .224, .225])]
    maps = np.lib.format.open_memmap(OUT / "maps.tmp.npy", mode="w+", dtype="float16",
                                     shape=(*mask.shape, 96, 5, 5))
    poses = np.empty((*mask.shape, 3), dtype="f")
    with ThreadPoolExecutor(5) as pool:
        for i in range(0, len(data), 16):
            sel = slice(i, i + 16)
            frames, angles, valid = zip(*pool.map(read, data.npz_path.iloc[sel]))
            np.testing.assert_array_equal(valid, mask[sel])
            poses[sel] = angles
            x = torch.from_numpy(np.concatenate(frames)).to(device).flip(-1)
            x = ((x.float() / 255 - mean) / std).permute(0, 3, 1, 2)
            z = net[:-1](x)
            maps[sel] = z.half().cpu().numpy().reshape(-1, 16, 96, 5, 5)
            if i == 0:
                ref = np.load(CACHE / "features.npy", mmap_mode="r")[:16].astype("f")
                pred = net[-1](z).mean((2, 3)).cpu().numpy().reshape(ref.shape)
                print("feature MAE", np.abs(pred-ref).mean(), flush=True)
                assert np.abs(pred-ref).mean() < .01
            if i % 1600 == 0:
                print(i, flush=True)
    del maps
    (OUT / "maps.tmp.npy").replace(OUT / "maps.npy")
    np.save(OUT / "poses.npy", poses)
    np.save(OUT / "paths.npy", data.npz_path.to_numpy(dtype=str))


if __name__ == "__main__":
    prepare()
