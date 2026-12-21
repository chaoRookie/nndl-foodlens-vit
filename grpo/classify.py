import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data import CaptionCollator, FoodCaptionDataset
from encoder import build_encoder
from config import Config
from grpo.run import datasets
from grpo.review import read, literal


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    root = Path("runs/grpo/full/E2")
    rows = read(root)
    cfg = Config()
    state = torch.load(root/"state.pt", map_location="cpu", weights_only=True)
    rec,_,ids,classes,tok = datasets(Path("parquet"),cfg)
    if state["classes"] != classes or list(rows) != ids:
        raise ValueError("label mismatch")
    encoder = build_encoder(cfg)
    head = torch.nn.Linear(cfg.embed_dim,len(classes))
    for key, part in (("enc.",encoder),("head.",head)):
        part.load_state_dict({k[len(key):]:v for k,v in state["net"].items() if k.startswith(key)})
        part.eval().cuda()
    valid = FoodCaptionDataset(rec,tok,"val",ids,cfg)
    cases = []
    for batch in DataLoader(valid,batch_size=24,collate_fn=CaptionCollator(),num_workers=2):
        features = encoder(batch["images"].cuda(),keep_cls_token=True)
        top = head(features[:,0]).topk(5,dim=1).indices.tolist()
        for idx,rank in zip(batch["indices"].tolist(),top,strict=True):
            names = [classes[j] for j in rank]
            cases.append(dict(index=idx,truth=rec.cats[idx],top=names,literal=literal(rows[idx])))
    if [x["index"] for x in cases]!=ids:
        raise ValueError("coverage")
    (root/"classifier.json").write_text(json.dumps(cases))
    print("top1",sum(x["truth"]==x["top"][0] for x in cases),"top5",sum(x["truth"] in x["top"] for x in cases))


if __name__=="__main__":
    main()
