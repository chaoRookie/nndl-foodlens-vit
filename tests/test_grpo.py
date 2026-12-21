import copy
import torch
import pytest
from config import Config
from decoder import TransformerDecoder
from encoder import ViTEncoder
from grpo.reward import Names, Cider
from grpo.policy import Policy, advantages, objective, sample, logp


def test_rule():
    r = Names(["takoyaki","chicken_salad","chinese_chicken_salad","deep-fried_peanuts","apple_strudel"], {"apple_strudel":["apple strudels"]})
    assert r.score("golden takoyaki with deep fried peanuts", "takoyaki") == 1
    assert r.score("some deep fried peanuts", "takoyaki") == -1
    assert r.score("a chinese chicken salad", "chicken_salad") == 0
    assert r.score("apple strudels", "apple_strudel") == 1
    for text in ["not takoyaki","takoyaki or deep fried peanuts","deep fried peanuts takoyaki","some food","takoyakix"]:
        assert r.score(text, "takoyaki") == 0


def test_reward_equivalence():
    from pycocoevalcap.cider.cider import Cider as Original
    refs = {0:"red red fruit on a table",1:"fresh fruit and bread",2:"some bread on a table",3:"one"}
    score = Cider(refs)
    pred = ["red red red fruit on a table","fresh fruit","","one"]
    _, expected = Original().compute_score({i:[s] for i,s in refs.items()}, {i:[s] for i,s in enumerate(pred)})
    assert [score(i,s) for i,s in enumerate(pred)] == pytest.approx(expected)


def test_group():
    out = advantages(torch.tensor([[-1.,-1.],[0.,1.],[3.,1.]]))
    assert out.tolist() == [[0.,0.],[-1.,1.],[1.,-1.]]


def test_clip():
    current = torch.tensor([[2.,0.],[.5,0.]]).clamp_min(.01).log()
    loss, kl = objective(current, torch.zeros_like(current), current, torch.tensor([[True,False]]*2), torch.tensor([1.,-1.]))
    assert loss.item() == pytest.approx(-.2)
    assert kl.item() == 0


def test_update(tmp_path):
    torch.manual_seed(72)
    policy = Policy(ViTEncoder(16,8,embed_dim=16,num_layers=1,num_heads=2), TransformerDecoder(12,16,1,2,32), 3,16).eval()
    cfg = Config(min_len=1,max_len=12)
    imgs = torch.randn(2,3,16,16)
    labels = torch.tensor([1,2])
    opt = policy.optimizer()
    memory = policy.enc(imgs)
    ids, old, mask = sample(policy.dec,memory,cfg,4)
    assert not (ids[:,0]<4).any()
    assert (ids[~mask]==0).all()
    assert (mask[:,1:] == (mask[:,:-1] & ids[:,:-1].ne(3))).all()
    current, cls = policy(imgs,ids,mask,cfg,labels)
    torch.testing.assert_close(old,current,atol=1e-5,rtol=1e-5)
    cls.backward(retain_graph=True)
    assert all(p.grad is None for p in policy.dec.parameters())
    assert policy.enc.cls_token.grad.abs().sum() > 0
    opt.zero_grad(set_to_none=True)
    pg,_ = objective(current,old,old,mask,advantages(torch.randn(2,4)))
    pg.backward(retain_graph=True)
    assert policy.head.weight.grad is None
    assert policy.enc.patch_embed.proj.weight.grad.abs().sum() > 0
    opt.zero_grad(set_to_none=True)
    initial = policy.head.weight.detach().clone()
    (pg+.1*cls).backward()
    opt.step()
    assert not torch.equal(initial,policy.head.weight)
    torch.save(policy.state_dict(),tmp_path/"net.pt")
    restored = copy.deepcopy(policy)
    restored.head.reset_parameters()
    restored.load_state_dict(torch.load(tmp_path/"net.pt",weights_only=True))
    torch.testing.assert_close(restored(imgs,ids,mask,cfg,labels)[1], policy(imgs,ids,mask,cfg,labels)[1])


def test_conflicting_reference():
    r = Names(["ayam_goreng", "fried_chicken", "takoyaki"])
    r.screen([("some fried chicken", "ayam_goreng")])
    assert r.score("fried chicken", "ayam_goreng") == 0
    assert r.score("fried chicken", "takoyaki") == -1


def test_paired():
    from grpo.review import summarize
    def records(d):
        return {i:dict(index=i,category="pie",ground_truth="pie",prediction="a pie",finished=True,metrics_scaled={"CIDEr-D":i+d}) for i in range(4)}
    data={"E0":records(0),"E1a":records(3)}
    report=summarize(data,list(range(4)))
    assert report["pairs"]["E1a-E0"]["ci95"]==[3.,3.]
    data["E1a"][2]["ground_truth"]="pasta"
    with pytest.raises(ValueError):
        summarize(data,list(range(4)))


def test_blind(tmp_path):
    import csv
    from grpo.review import FIELDS,MODELS,tally
    key={"image":{"index":123,"models":MODELS}}
    data={m:{123:{"prediction":"dish"}} for m in MODELS}
    path=tmp_path/"review.csv"
    with path.open("w") as f:
        w=csv.writer(f)
        w.writerow(FIELDS)
        for i,pos in enumerate("ABCD"):
            w.writerow(["image",pos,"dish","正确" if i else "错误",1,1,"否","否","否",4-i,""])
    assert tally(path,key,data)["pairs"]["E2-E0"]=={"胜":1,"主菜减少":1}
    path.write_text(path.read_text().replace("dish","fish"))
    with pytest.raises(ValueError):
        tally(path,key,data)


def test_audit(tmp_path):
    import json
    from grpo.audit import audit
    dest = tmp_path/"batches"
    dest.mkdir()
    payload=dict(indices=[9,10],dish=[-1]*8+[0]*7+[1],sentences=[""]*16,cider=[0]*16,
                 report=dict(seen=2,updates=[[0]*5]*2,elapsed=1,peak_mib=42))
    (dest/"00002.json").write_text(json.dumps(payload))
    ids,result=audit(tmp_path)
    assert ids==[9,10]
    assert result["groups"]=={"all_negative":1,"no_positive":1,"mixed":1}
    with pytest.raises(ValueError):
        audit(tmp_path,[10,9])


def test_scst_pair():
    from grpo.policy import scst_loss
    torch.manual_seed(42)
    d=TransformerDecoder(12,16,1,2,32).eval()
    mem=torch.randn(3,4,16)
    cfg=Config(min_len=1,max_len=9)
    ids,old,mask=sample(d,mem,cfg,2,True)
    from decoder import greedy_decode
    greedy=greedy_decode(d,mem,min_len=1,max_len=9,banned_ids=(0,1,2))
    for row,expected in zip(ids[1::2],greedy,strict=True):
        assert row[row>3].tolist()==expected["token_ids"]
    x=logp(d,mem,ids[::2],mask[::2],cfg)
    torch.testing.assert_close(x,old[::2],atol=1e-5,rtol=1e-5)
    x.retain_grad()
    scst_loss(x,mask[::2],torch.tensor([[1.,0.],[0.,1.],[1.,1.]])).backward()
    assert x.grad[0,0]<0 and x.grad[1,0]>0 and not x.grad[2].any()
    assert not x.grad[~mask[::2]].any()


def test_mixed():
    from grpo.policy import combined
    from train import label_smoothed_cross_entropy
    p=Policy(ViTEncoder(16,8,embed_dim=16,num_layers=1,num_heads=2),TransformerDecoder(12,16,1,2,32),3,16).eval()
    imgs=torch.randn(2,3,16,16)
    labels=torch.tensor([1,0])
    target=torch.tensor([[2,5,4,3],[2,6,3,0]])
    cfg=Config()
    _,cls,ce=p(imgs,None,None,cfg,labels,target)
    expected=label_smoothed_cross_entropy(p.dec(target[:,:-1],p.enc(imgs)),target[:,1:])
    torch.testing.assert_close(ce,expected)
    assert combined("E3",None,ce,cls) is ce
    assert combined("E5",1,2,3)==pytest.approx(1.2)
    assert combined("E6",1,2,3)==pytest.approx(1.5)
    combined("E6",ce*0,ce,cls).backward()
    assert all(any(t.grad is not None for t in component.parameters()) for component in [p.enc,p.dec,p.head])


def test_second_audit(tmp_path):
    import json
    from grpo.audit import audit
    for mode,rewards in (("E3",[]),("E4",[1,0,0,1])):
        dest=tmp_path/mode/"batches"
        dest.mkdir(parents=True)
        obj=dict(indices=[42],dish=[0]*len(rewards),sentences=[""]*len(rewards),cider=rewards,
                 report=dict(seen=1,updates=[[0]*6]*2,elapsed=1,peak_mib=1))
        (dest/"00001.json").write_text(json.dumps(obj))
        _,result=audit(tmp_path/mode,[42])
        assert result["last_kl"] is None
        assert result["groups"]==({} if mode=="E3" else {"positive":1,"negative":1})


def test_new_blind(tmp_path):
    import csv
    from grpo.review import FIELDS,EXTRA,tally
    modes=("E0",)+EXTRA
    path=tmp_path/"blind.csv"
    with path.open("w") as f:
        w=csv.writer(f)
        w.writerow(FIELDS)
        for i,pos in enumerate("ABCDE"):
            w.writerow(["photo",pos,"dish","未知",0,0,"否","否","否",i+1,""])
    r=tally(path,{"photo":{"models":modes,"index":1}},{m:{1:{"prediction":"dish"}} for m in modes})
    assert r["pairs"]["E6-E4"]["负"]==1
    assert "E1a-E0" not in r["pairs"]


def test_finalists(tmp_path):
    import csv
    from collections import Counter
    from grpo.review import FINALISTS,FIELDS,balanced_positions,tally
    order=balanced_positions(100)
    assert len(order)==100
    assert all(set(s)==set(FINALISTS) for s in order)
    assert all(sorted(Counter(col).values())==[33,33,34] for col in zip(*order))
    f=tmp_path/"final.csv"
    with f.open("w") as output:
        w=csv.writer(output)
        w.writerow(FIELDS)
        for i,pos in enumerate("ABC"):
            w.writerow(["image",pos,"dish","正确",0,0,"否","否","否",i+1,""])
    results=tally(f,{"image":{"index":1,"models":FINALISTS}},{m:{1:{"prediction":"dish"}} for m in FINALISTS})
    assert set(results["pairs"])=={"E6-E1a","E1a-E0","E6-E0"}
    assert results["pairs"]["E6-E1a"]["负"]==1
