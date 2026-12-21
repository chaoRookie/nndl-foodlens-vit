import argparse
import hashlib
import json
from pathlib import Path

import torch

from infer import load_model_from_checkpoint
from train import atomic_torch_save


def export(folder, config):
    state = torch.load(folder/"state.pt", map_location="cpu", weights_only=True, mmap=True)
    if state["mode"] != folder.name or state["seen"] != 17775:
        raise ValueError("incomplete run")
    output = folder/"model.pt"
    payload = {"kind":"model", "config":config, "grpo_mode":state["mode"]}
    for tag,prefix in (("encoder","enc."),("decoder","dec.")):
        payload[tag] = {k[len(prefix):]:v for k,v in state["net"].items() if k.startswith(prefix)}
    atomic_torch_save(payload,output)
    enc,dec,_,_ = load_model_from_checkpoint(output,device="cpu")
    for tag,model in (("encoder",enc),("decoder",dec)):
        if any(not torch.equal(payload[tag][k],v) for k,v in model.state_dict().items()):
            raise RuntimeError(tag)
    with output.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--base",type=Path,default=Path("../nndl-foodlens-vit/runs/baseline_ep15/epoch_13.pt"))
    parser.add_argument("--root",type=Path,default=Path("runs/grpo/full"))
    parser.add_argument("--modes",nargs="+",default=["E1a","E1b","E2"])
    args=parser.parse_args()
    torch.set_num_threads(4)
    config=torch.load(args.base,map_location="meta",weights_only=True)["config"]
    print(json.dumps({mode:export(args.root/mode,config) for mode in args.modes},indent=2))


if __name__=="__main__":
    main()
