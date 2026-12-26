#!/usr/bin/env python3
"""Print padded token lengths and GELU tensor sizes for the first batches."""
import argparse, json, os, sys
sys.path.insert(0, "/workspace/FlagScale")
from omegaconf import OmegaConf
from transformers import AutoTokenizer
from flagscale.train.datasets.retrieval import build_split_loaders

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--conf", default="/workspace/FlagScale/examples/retrieval/conf/train/bge_m3.yaml")
    ap.add_argument("--max-samples", type=int, default=600)
    ap.add_argument("--batches", type=int, default=24)
    ap.add_argument("--out", required=True)
    a=ap.parse_args()
    cfg=OmegaConf.load(a.conf)
    cfg.data.max_samples=int(a.max_samples)
    tok=AutoTokenizer.from_pretrained(str(cfg.model.model_path), local_files_only=True)
    loaders=build_split_loaders(str(cfg.task), cfg.data, int(cfg.batch_size), pin_memory=False, seed=42)
    stream=iter(loaders[0])
    rows=[]
    for i in range(a.batches):
        batch=next(stream)
        lens={}
        for key in sorted(batch):
            feats=tok(list(batch[key]), padding=True, truncation=True, max_length=int(cfg.model.max_length), return_tensors="pt")
            lens[key]=int(feats["input_ids"].shape[1])
        rows.append({"batch":i,"lengths":lens,"max_len":max(lens.values()),
                     "gelu_shape":[int(cfg.batch_size), max(lens.values()), 4096]})
        print(i, lens, "max", max(lens.values()), flush=True)
    json.dump({"max_samples":a.max_samples,"batches":rows},open(a.out,"w"),indent=1)
    print("saved",a.out)
if __name__=="__main__": main()
