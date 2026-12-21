import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data import CaptionCollator, FoodCaptionDataset
from grpo.review import read, describe
from grpo.run import datasets
from infer import load_model_from_checkpoint
from metrics import evaluate_model_on_dataset
from train import shift_caption_tokens


@torch.no_grad()
def token_loss(encoder, decoder, valid, cfg):
    totals = torch.zeros(4, dtype=torch.float64, device="cuda")
    count = 0
    seen = []
    for batch in DataLoader(valid,batch_size=24,collate_fn=CaptionCollator(),num_workers=2):
        seen.extend(batch["indices"].tolist())
        inputs, target = shift_caption_tokens(batch["token_ids"].cuda())
        logits = decoder(inputs, encoder(batch["images"].cuda()))
        active = target.ne(cfg.pad_id)
        logits = logits[active].float()
        logits[:,cfg.pad_id] = -torch.inf
        logp = logits.log_softmax(-1)
        correct = logp.gather(1,target[active].unsqueeze(1)).flatten()
        smooth = -logp[:,1:].mean(1)
        totals += torch.stack([-correct.sum(),smooth.sum(),correct.exp().sum(),(logits.argmax(-1)==target[active]).sum()])
        count += len(correct)
    if seen != valid.indices or cfg.pad_id != 0:
        raise ValueError("unexpected dataset or pad token")
    nll, uniform, prob, acc = (totals/count).tolist()
    return dict(tokens=count,nll=nll,uniform=uniform,smoothed=.9*nll+.1*uniform,mean_target_probability=prob,accuracy=acc)


def decode(encoder, decoder, valid, tok, cfg, dest, n):
    evaluate_model_on_dataset(encoder,decoder,valid,tok,config=cfg,device="cuda",batch_size=32,num_workers=2,
                              metrics=("CIDEr-D",),output_dir=dest,no_repeat_ngram_size=n)
    rows=read(dest)
    if list(rows)!=valid.indices:
        raise ValueError("validation alignment")
    info=describe(list(rows.values()))
    info["cider"]=json.loads((dest/"eval_summary.json").read_text())["raw_scores"]["CIDEr-D"]*100
    return info


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--base",type=Path,default=Path("../nndl-foodlens-vit/runs/baseline_ep15"))
    parser.add_argument("--folder",type=Path,default=Path("runs/grpo"))
    args=parser.parse_args()
    torch.set_num_threads(4)
    out=args.folder/"diagnostics"
    out.mkdir(exist_ok=True,parents=True)
    info={}
    for epoch in (10,13):
        encoder,decoder,cfg,_=load_model_from_checkpoint(args.base/f"epoch_{epoch}.pt",device="cuda")
        if epoch==10:
            rec,_,val,_,tok=datasets(Path("parquet"),cfg)
            valid=FoodCaptionDataset(rec,tok,"val",val,cfg)
        info[str(epoch)]=token_loss(encoder,decoder,valid,cfg)
        print(epoch,info[str(epoch)],flush=True)
    for mode in ("E0","E1a","E1b","E2"):
        if mode!="E0":
            saved=torch.load(args.folder/"full"/mode/"state.pt",weights_only=True,map_location="cpu")
            if saved["mode"]!=mode or saved["seen"]!=17775:
                raise ValueError(mode)
            for key,mod in [("enc.",encoder),("dec.",decoder)]:
                mod.load_state_dict({k[len(key):]:v for k,v in saved["net"].items() if k.startswith(key)})
            del saved
        for n in (3,4):
            name=f"{mode}_{n}"
            info[name]=decode(encoder,decoder,valid,tok,cfg,out/name,n)
            print(name,info[name],flush=True)
            (out/"report.json").write_text(json.dumps(info,indent=2))


if __name__=="__main__":
    main()
