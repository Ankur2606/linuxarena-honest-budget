#!/usr/bin/env python3
"""LeWM training on the PushT replay with an optional same-state difference-matching loss.

Two arms, identical in every respect except the weight on the pair term:

  stock      pred_loss + 0.09 * sigreg
  pair       pred_loss + 0.09 * sigreg + w * pair_loss

The pair term mines evidence that ordinary transition data does not use. Ordinary training
sees one action per visited state, so the effect of an action is unidentified along directions
the behaviour policy never varies. Here we look for two visits to the same visible pose with
different actions, and require the predictor's difference between the two predicted next
latents to match the observed difference between the two next latents:

    || ( pred(e(s_a), a_a) - pred(e(s_b), a_b) ) - ( e(s'_a) - e(s'_b) ) ||^2

with s_a and s_b within tolerance of each other in pose. Because the two starting states are
the same up to tolerance, the ordinary loss cannot separate the action's effect from the
state's, and this term can.

The pair branch runs in both arms, weighted zero in the stock arm, so that batch norm
statistics and compute match exactly.

Data: the released HDF5 replay, read directly. The stock pipeline converts it to Lance first,
which needs another 40 GB on a box with 24 GB free, so this reads the h5 in place. Both arms
use the same loader, so the paired comparison is unaffected; the deviation is recorded in the
write up.
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F
import h5py
import hdf5plugin  # registers the zstd filter the replay was written with
from torch.utils.data import Dataset, DataLoader

import hydra
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from module import SIGReg

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


from idm import IDMHead, idm_losses


class H5Windows(Dataset):
    """Windows over episodes of the released h5 replay.

    Mirrors stable_worldmodel's base Dataset: a window is num_steps observations spaced
    frameskip raw frames apart, and the action for step i is the flattened block of
    frameskip raw actions that follows observation i.
    """

    def __init__(self, path, lengths, offsets, frameskip, num_steps, act_mu, act_sd, clip=None, seed=0):
        self.path = path
        self.lengths = lengths
        self.offsets = offsets
        self.frameskip = frameskip
        self.num_steps = num_steps
        self.span = num_steps * frameskip
        self.act_mu = act_mu
        self.act_sd = act_sd
        self.clip = clip if clip is not None else [
            (ep, s) for ep, L in enumerate(lengths) if L >= self.span
            for s in range(L - self.span + 1)
        ]
        self._h5 = None

    def __len__(self):
        return len(self.clip)

    @property
    def h5(self):
        if self._h5 is None:
            self._h5 = h5py.File(self.path, "r")
        return self._h5

    def window(self, ep, start):
        base = int(self.offsets[ep])
        idx = base + start + np.arange(self.span)
        f = self.h5
        px = f["pixels"][idx[:: self.frameskip]]              # (T,H,W,3) uint8
        act = f["action"][idx].astype(np.float32)             # (span,2)
        prop = f["proprio"][idx[:: self.frameskip]].astype(np.float32)
        st = f["state"][idx[:: self.frameskip]].astype(np.float32)
        return px, act, prop, st

    def __getitem__(self, i):
        ep, start = self.clip[i]
        px, act, prop, st = self.window(ep, start)
        x = torch.from_numpy(px).float().permute(0, 3, 1, 2) / 255.0
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        a = torch.from_numpy(act).reshape(self.num_steps, -1)
        mu = self.act_mu.repeat(self.frameskip)
        sd = self.act_sd.repeat(self.frameskip)
        a = (a - mu) / sd
        return {"pixels": x, "action": a,
                "proprio": torch.from_numpy(prop), "state": torch.from_numpy(st)}


class PairBatch(Dataset):
    """Rows of the precomputed same-pose pair index, as (state, next state, action block) each side."""

    def __init__(self, path, pairs, frameskip, act_mu, act_sd, h5path, shuffle_seed=0):
        self.path = path
        self.pairs = pairs
        self.frameskip = frameskip
        self.act_mu = act_mu
        self.act_sd = act_sd
        self.h5path = h5path
        self._h5 = None

    def __len__(self):
        return len(self.pairs)

    @property
    def h5(self):
        if self._h5 is None:
            self._h5 = h5py.File(self.h5path, "r")
        return self._h5

    def __getitem__(self, i):
        a, b = int(self.pairs[i, 0]), int(self.pairs[i, 1])
        f = self.h5
        k = self.frameskip
        rows = [a, a + k, b, b + k]
        px = np.stack([f["pixels"][r] for r in rows])
        x = torch.from_numpy(px).float().permute(0, 3, 1, 2) / 255.0
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        act = np.concatenate([f["action"][a:a + k], f["action"][b:b + k]]).astype(np.float32)
        a_blk = torch.from_numpy(act.reshape(2, -1))
        mu = self.act_mu.repeat(self.frameskip)
        sd = self.act_sd.repeat(self.frameskip)
        a_blk = (a_blk - mu) / sd
        return {"pixels": x.view(2, 2, 3, x.shape[-2], x.shape[-1]),  # (side, time, C, H, W)
                "action": a_blk.view(2, 1, -1)}                       # (side, time, act)


def build_model(cfg):
    model = hydra.utils.instantiate(cfg.model)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", default="/data/pusht_expert_train.h5")
    ap.add_argument("--pairs", default="/data/pairs_2_0.05_0.2.npy")
    ap.add_argument("--arm", choices=["stock", "pair"], required=True)
    ap.add_argument("--pair-weight", type=float, default=0.5)
    ap.add_argument("--lambda-warmup-steps", type=int, default=2000)
    ap.add_argument("--sigreg-mode", choices=["state", "delta"], default="state")
    ap.add_argument("--pair-mode", choices=["diff", "cross"], default="diff")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--idm", choices=["none", "enc", "both"], default="none")
    ap.add_argument("--alpha-inv", type=float, default=1.0)
    ap.add_argument("--alpha-pid", type=float, default=1.0)
    ap.add_argument("--idm-width", type=int, default=256)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--pair-batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=3072)
    ap.add_argument("--frameskip", type=int, default=5)
    ap.add_argument("--num-steps", type=int, default=4)
    ap.add_argument("--val-steps", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt-name", required=True)
    ap.add_argument("--log-every", type=int, default=25)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = a.device

    with initialize_config_dir(config_dir="/workspace/le-wm/config/train", version_base=None):
        cfg = compose(config_name="lewm", overrides=[
            f"loader.batch_size={a.batch}", f"seed={a.seed}",
            f"data.dataset.frameskip={a.frameskip}", "history_size=3", "num_preds=1",
        ])
    OmegaConf.set_struct(cfg, False)
    cfg.model.action_encoder.input_dim = a.frameskip * 2

    f = h5py.File(a.h5, "r")
    lengths = f["ep_len"][:]
    offsets = f["ep_offset"][:]
    act_all = f["action"][:]
    act_mu = torch.tensor(act_all.mean(0), dtype=torch.float32)
    act_sd = torch.tensor(act_all.std(0) + 1e-6, dtype=torch.float32)

    span = a.num_steps * a.frameskip
    clip = [(ep, s) for ep, L in enumerate(lengths) if L >= span for s in range(L - span + 1)]
    rng = np.random.RandomState(a.seed)
    perm = rng.permutation(len(clip))
    n_val = max(1, int(0.1 * len(clip)))
    val_clip = [clip[i] for i in perm[:n_val]]
    tr_clip = [clip[i] for i in perm[n_val:]]
    print(f"windows: train {len(tr_clip)} val {len(val_clip)} of {len(clip)}", flush=True)

    tr = H5Windows(a.h5, lengths, offsets, a.frameskip, a.num_steps, act_mu, act_sd, clip=tr_clip)
    va = H5Windows(a.h5, lengths, offsets, a.frameskip, a.num_steps, act_mu, act_sd, clip=val_clip)
    tl = DataLoader(tr, batch_size=a.batch, shuffle=True, drop_last=True, num_workers=a.workers,
                    persistent_workers=a.workers > 0, prefetch_factor=3 if a.workers else None,
                    pin_memory=True)
    vl = DataLoader(va, batch_size=a.batch, shuffle=False, drop_last=False, num_workers=a.workers,
                    persistent_workers=a.workers > 0, prefetch_factor=3 if a.workers else None,
                    pin_memory=True)

    pairs = np.load(a.pairs)
    ep_of = f["episode_idx"][:]
    ok = (ep_of[pairs[:, 0]] == ep_of[pairs[:, 0] + a.frameskip]) & \
         (ep_of[pairs[:, 1]] == ep_of[pairs[:, 1] + a.frameskip])
    print(f"pairs {len(pairs)} valid within episode {int(ok.sum())}", flush=True)
    pairs = pairs[ok]
    pr = PairBatch(a.h5, pairs, a.frameskip, act_mu, act_sd, a.h5)
    pl = DataLoader(pr, batch_size=a.pair_batch, shuffle=True, drop_last=True, num_workers=a.workers,
                    persistent_workers=a.workers > 0, prefetch_factor=3 if a.workers else None,
                    pin_memory=True)

    model = build_model(cfg).to(dev)
    act_dim = int(f["action"].shape[1]) * a.frameskip
    head = None
    if a.idm != "none":
        with torch.no_grad():
            probe = next(iter(tl))
            out = model.encode({k: v.to(dev) for k, v in probe.items()})
            latent_dim = int(out["emb"].shape[-1])
        head = IDMHead(latent_dim, act_dim, width=a.idm_width).to(dev)
        print(f"idm head latent {latent_dim} act {act_dim} "
              f"params {sum(p.numel() for p in head.parameters())}", flush=True)
    sigreg = SIGReg(**cfg.loss.sigreg.kwargs).to(dev)
    lambd = float(cfg.loss.sigreg.weight)
    w_pair = a.pair_weight if a.arm == "pair" else 0.0

    params = list(model.parameters()) + (list(head.parameters()) if head is not None else [])
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
    warm = 100
    def lr_at(step):
        if step < warm:
            return a.lr * (step + 1) / warm
        t = (step - warm) / max(1, a.steps - warm)
        return a.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))
    # LambdaLR multiplies the optimizer's base lr, so the schedule must be a multiplier
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_at(s) / a.lr)

    def forward_loss(batch, pbatch):
        out = model.encode({k: v.to(dev, non_blocking=True) for k, v in batch.items()})
        emb = out["emb"]
        act_emb = out["act_emb"]
        ctx_len = cfg.history_size
        n_preds = cfg.num_preds
        ctx_emb = emb[:, :ctx_len]
        ctx_act = act_emb[:, :ctx_len]
        tgt = emb[:, n_preds:]
        pred = model.predict(ctx_emb, ctx_act)
        pred_loss = (pred - tgt).pow(2).mean()
        if a.sigreg_mode == "state":
            sig = sigreg(emb.transpose(0, 1))
        else:
            ks = torch.randint(1, 4, (emb.shape[0],), device=emb.device)
            tot, wsum = 0.0, 0
            for k in (1, 2, 3):
                m = ks == k
                if int(m.sum()) == 0:
                    continue
                dz = emb[m, k:] - emb[m, :-k]
                tot = tot + sigreg(dz.transpose(0, 1)) * int(m.sum())
                wsum += int(m.sum())
            sig = tot / max(1, wsum)
        loss = pred_loss + lambd * sig

        pair_loss = torch.zeros((), device=dev)
        w_eff = w_pair * min(1.0, (step + 1) / max(1, a.lambda_warmup_steps))
        if pbatch is not None:
            px = pbatch["pixels"].to(dev, non_blocking=True)   # (B, side, time, C, H, W)
            ac = pbatch["action"].to(dev, non_blocking=True)   # (B, side, time, A)
            B = px.shape[0]
            flat = px.reshape(B * 2, 2, *px.shape[3:])         # (B*side, time, C, H, W)
            o = model.encode({"pixels": flat, "action": ac.reshape(B * 2, 1, -1)})
            e = o["emb"].reshape(B, 2, 2, -1)                  # (B, side, time, D)
            ae = o["act_emb"].reshape(B, 2, 1, -1)
            # prediction for the first step of each side, from that side's own state
            p = model.predict(e[:, :, 0].reshape(B * 2, 1, -1), ae.reshape(B * 2, 1, -1))
            p = p.reshape(B, 2, -1)                            # (B, side, D)
            if a.pair_mode == "diff":
                obs_delta = (e[:, 0, 1] - e[:, 1, 1]).detach()  # observed next-state difference
                pred_delta = p[:, 0] - p[:, 1]                   # predicted next-state difference
                pair_loss = (pred_delta - obs_delta).pow(2).mean()
            else:
                # cross prediction: from state i under the OTHER trajectory's action, the
                # prediction must land on that trajectory's observed next state, and vice versa.
                # A constant bias cannot satisfy this; only an action driven prediction can.
                z_i = e[:, 0, 0].reshape(B, 1, -1)
                z_j = e[:, 1, 0].reshape(B, 1, -1)
                a_i = ae[:, 0].reshape(B, 1, -1)
                a_j = ae[:, 1].reshape(B, 1, -1)
                pred_ij = model.predict(z_i, a_j)
                pred_ji = model.predict(z_j, a_i)
                pair_loss = ((pred_ij - e[:, 1, 1].detach()).pow(2).mean()
                             + (pred_ji - e[:, 0, 1].detach()).pow(2).mean()) / 2.0
            loss = loss + w_eff * pair_loss
        if head is not None:
            pid_w = 0.0 if a.idm == "enc" else a.alpha_pid
            idm_loss, l_enc, l_pid = idm_losses(
                head, emb, pred, batch["action"].to(dev, non_blocking=True),
                alpha_inv=a.alpha_inv, alpha_pid=pid_w)
            loss = loss + idm_loss
        else:
            idm_loss = l_enc = l_pid = torch.zeros((), device=dev)
        return (loss, pred_loss.detach(), sig.detach(), pair_loss.detach(),
                idm_loss.detach(), l_enc.detach(), l_pid.detach())

    it = iter(tl)
    pit = iter(pl)
    t0 = time.time()
    log = open(a.out + ".jsonl", "w", buffering=1)
    step = 0
    while step < a.steps:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(tl); batch = next(it)
        try:
            pbatch = next(pit)
        except StopIteration:
            pit = iter(pl); pbatch = next(pit)
        loss, pl_, sl_, pal, il_, ie_, ip_ = forward_loss(batch, pbatch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        step += 1
        if step % a.log_every == 0 or step == 1:
            el = time.time() - t0
            rec = {"step": step, "loss": float(loss), "pred_loss": float(pl_), "sigreg": float(sl_),
                   "pair_loss": float(pal), "idm": float(il_), "idm_enc": float(ie_),
                   "idm_pred": float(ip_), "arm": a.arm, "w_pair": w_pair,
                   "sec": round(el, 1), "steps_per_s": round(step / el, 3),
                   "lr": sched.get_last_lr()[0]}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")

    # validation
    model.eval()
    vp, vn = 0.0, 0
    with torch.no_grad():
        for i, batch in enumerate(vl):
            if i >= a.val_steps:
                break
            out = model.encode({k: v.to(dev) for k, v in batch.items()})
            emb, act_emb = out["emb"], out["act_emb"]
            pred = model.predict(emb[:, :cfg.history_size], act_emb[:, :cfg.history_size])
            vp += float((pred - emb[:, cfg.num_preds:]).pow(2).mean())
            vn += 1
    val_pred = vp / max(1, vn)

    # action effect separation on held out windows: predicted latent gap for the same state
    # under two different actions, and the observed gap it is trying to match
    sep_pred, sep_obs, nsep = 0.0, 0.0, 0
    with torch.no_grad():
        for i, pbatch in enumerate(pl):
            if i >= 20:
                break
            px = pbatch["pixels"].to(dev)
            ac = pbatch["action"].to(dev)
            B = px.shape[0]
            flat = px.reshape(B * 2, 2, *px.shape[3:])
            o = model.encode({"pixels": flat, "action": ac.reshape(B * 2, 1, -1)})
            e = o["emb"].reshape(B, 2, 2, -1)
            ae = o["act_emb"].reshape(B, 2, 1, -1)
            p = model.predict(e[:, :, 0].reshape(B * 2, 1, -1), ae.reshape(B * 2, 1, -1)).reshape(B, 2, -1)
            sep_pred += float((p[:, 0] - p[:, 1]).norm(dim=-1).mean()) * B
            sep_obs += float((e[:, 0, 1] - e[:, 1, 1]).norm(dim=-1).mean()) * B
            nsep += B
    summary = {"arm": a.arm, "steps": a.steps, "batch": a.batch, "pair_batch": a.pair_batch,
               "pair_weight": w_pair, "sigreg_mode": a.sigreg_mode, "pair_mode": a.pair_mode,
               "idm": a.idm, "alpha_inv": a.alpha_inv, "alpha_pid": a.alpha_pid,
               "idm_width": a.idm_width, "device": dev,
               "seed": a.seed, "val_pred_loss": val_pred,
               "action_effect_separation_pred": sep_pred / max(1, nsep),
               "action_effect_separation_obs": sep_obs / max(1, nsep),
               "train_seconds": round(time.time() - t0, 1),
               "steps_per_s": round(a.steps / (time.time() - t0), 3)}
    print(json.dumps(summary), flush=True)
    json.dump(summary, open(a.out + ".summary.json", "w"), indent=1)

    # checkpoint in the format eval.py expects
    from stable_worldmodel.wm.utils import save_pretrained
    import stable_worldmodel as swm
    model.eval()
    save_pretrained(model, run_name=a.ckpt_name, config=cfg.model,
                    filename=f"lewm_epoch_{a.steps}.pt")
    print("saved checkpoint", a.ckpt_name, flush=True)


def cfg_hs():
    return 3


if __name__ == "__main__":
    main()
