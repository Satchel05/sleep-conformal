"""Train the CNN once, then save softmax probabilities for calib, SC test and ST test.

Usage: python -m src.train [--epochs 30] [--patience 5]
The calibration subjects are never touched until the final prediction pass.
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score
from torch import nn

from src import config as C
from src.data import load_split
from src.model import SleepCNN


def device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def predict_proba(model, x: np.ndarray, dev, bs: int = 1024) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        xb = torch.from_numpy(x[i : i + bs].astype(np.float32)).unsqueeze(1).to(dev)
        out.append(torch.softmax(model(xb), 1).float().cpu().numpy())
    return np.concatenate(out)


def classifier_metrics(y, pred, name):
    row = dict(split=name, n=len(y), accuracy=(y == pred).mean(),
               macro_f1=f1_score(y, pred, average="macro"), kappa=cohen_kappa_score(y, pred))
    for s, f in zip(C.STAGES, f1_score(y, pred, average=None, labels=range(C.N_CLASSES))):
        row[f"f1_{s}"] = f
    cm = pd.DataFrame(confusion_matrix(y, pred, labels=range(C.N_CLASSES)),
                      index=[f"true_{s}" for s in C.STAGES], columns=[f"pred_{s}" for s in C.STAGES])
    cm.to_csv(C.RESULTS / f"confusion_{name}.csv")
    return row


def main(max_epochs: int, patience: int, bs: int, lr: float):
    torch.manual_seed(C.SEED)
    np.random.seed(C.SEED)
    dev = device()
    print(f"device: {dev}", flush=True)

    x_tr, m_tr = load_split("train")
    x_va, m_va = load_split("val")
    y_tr, y_va = m_tr.y.to_numpy(), m_va.y.to_numpy()
    print(f"train {len(y_tr)} epochs, val {len(y_va)} epochs", flush=True)

    counts = np.bincount(y_tr, minlength=C.N_CLASSES)
    weights = torch.tensor(counts.sum() / (C.N_CLASSES * counts), dtype=torch.float32, device=dev)
    print("class weights:", dict(zip(C.STAGES, weights.cpu().numpy().round(2))), flush=True)

    model = SleepCNN(C.N_CLASSES).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    rng = np.random.default_rng(C.SEED)
    best, best_epoch, bad = -1.0, 0, 0
    ckpt = C.RESULTS / "cnn_best.pt"
    log = []

    for ep in range(1, max_epochs + 1):
        t0 = time.time()
        model.train()
        perm = rng.permutation(len(y_tr))
        total = 0.0
        for i in range(0, len(perm), bs):
            b = np.sort(perm[i : i + bs])
            xb = torch.from_numpy(x_tr[b].astype(np.float32)).unsqueeze(1).to(dev)
            yb = torch.from_numpy(y_tr[b]).to(dev)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        val_pred = predict_proba(model, x_va, dev).argmax(1)
        f1 = f1_score(y_va, val_pred, average="macro")
        log.append(dict(epoch=ep, train_loss=total / len(y_tr), val_macro_f1=f1))
        print(f"epoch {ep:2d}  loss {total / len(y_tr):.4f}  val macro-F1 {f1:.4f}  ({time.time() - t0:.0f}s)",
              flush=True)
        if f1 > best:
            best, best_epoch, bad = f1, ep, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= patience:
                print(f"early stop; best epoch {best_epoch} (val macro-F1 {best:.4f})", flush=True)
                break
    pd.DataFrame(log).to_csv(C.RESULTS / "train_log.csv", index=False)
    del x_tr

    model.load_state_dict(torch.load(ckpt, map_location=dev))
    frames, rows = [], []
    for split in ("val", "calib", "sc_test", "st_test"):
        x, m = (x_va, m_va) if split == "val" else load_split(split)
        p = predict_proba(model, x, dev)
        for k, s in enumerate(C.STAGES):
            m[f"p_{s}"] = p[:, k]
        frames.append(m)
        if split in ("sc_test", "st_test"):
            rows.append(classifier_metrics(m.y.to_numpy(), p.argmax(1), split))
    pd.concat(frames, ignore_index=True).to_parquet(C.RESULTS / "probs.parquet", index=False)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(C.RESULTS / "classifier_metrics.csv", index=False)
    pd.set_option("display.width", 200)
    print(metrics.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    a = ap.parse_args()
    main(a.epochs, a.patience, a.bs, a.lr)
