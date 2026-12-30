#!/usr/bin/env python3
"""Falsifier readouts for the LeWM arms, computed on fixed held out samples.

Three numbers per checkpoint, none of them taken from the training logs:

  l_diff          mean squared difference between the predicted next-latent difference and
                  the observed one, over a fixed held out set of same pose pairs. This is the
                  arm 1 kill criterion, measured once on the same pairs for every arm so the
                  comparison is not confounded by which batch happened to be sampled.

  action_response mean over states of the variance, across sampled actions, of the predicted
                  latent delta. For a fixed state the model should predict different outcomes
                  for different actions; if this is flat the pair loss is being satisfied
                  without identifying the action response, which is the arm 1 falsifier.

  pos_r2          R squared of a linear probe from z to block position, fit on held out frames.
                  This is the arm 2 falsifier: if the state no longer carries the scene, the
                  delta regulariser has made planning worse rather than better.

Usage:
  python3 diag.py --ckpt lewm_pair --pairs /data/pairs_2_0.05_0.2.npy
"""
import argparse, json
import numpy as np
import torch
import h5py
import hdf5plugin

import stable_worldmodel as swm

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
H5 = "/data/pusht_expert_train.h5"


def prep(px):
    x = torch.from_numpy(np.asarray(px)).float().permute(0, 3, 1, 2) / 255.0
    return (x - IMAGENET_MEAN) / IMAGENET_STD


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pairs", default="/data/pairs_2_0.05_0.2.npy")
    ap.add_argument("--n-pairs", type=int, default=1024)
    ap.add_argument("--n-states", type=int, default=256)
    ap.add_argument("--n-actions", type=int, default=16)
    ap.add_argument("--frameskip", type=int, default=5)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    dev = "cuda"

    model = swm.wm.utils.load_pretrained(a.ckpt).to(dev).eval()
    f = h5py.File(H5, "r")
    act_all = f["action"][:]
    mu = torch.tensor(act_all.mean(0), dtype=torch.float32).repeat(a.frameskip)
    sd = torch.tensor(act_all.std(0) + 1e-6, dtype=torch.float32).repeat(a.frameskip)
    ep_of = f["episode_idx"][:]
    n = len(ep_of)

    pairs = np.load(a.pairs)
    ok = (ep_of[pairs[:, 0]] == ep_of[pairs[:, 0] + a.frameskip]) & \
         (ep_of[pairs[:, 1]] == ep_of[pairs[:, 1] + a.frameskip])
    pairs = pairs[ok]
    rng = np.random.RandomState(12345)
    sel = rng.choice(len(pairs), size=min(a.n_pairs, len(pairs)), replace=False)
    pairs = pairs[sel]

    k = a.frameskip
    with torch.no_grad():
        # ---- l_diff on fixed pairs
        acc, nb = 0.0, 0
        for i in range(0, len(pairs), 32):
            chunk = pairs[i:i + 32]
            rows = [[p[0], p[0] + k, p[1], p[1] + k] for p in chunk]
            xs = [prep(np.stack([f["pixels"][r] for r in rw])) for rw in rows]   # (4,3,H,W) each
            x = torch.stack(xs).to(dev)                                          # (B,4,3,H,W)
            act = np.stack([np.concatenate([f["action"][p[0]:p[0] + k], f["action"][p[1]:p[1] + k]]) for p in chunk])
            ac = torch.from_numpy(act.reshape(len(chunk), 2, -1))
            ac = ((ac - mu) / sd).to(dev)
            o = model.encode({"pixels": x.reshape(len(chunk) * 2, 2, 3, 224, 224).contiguous(),
                              "action": ac.reshape(len(chunk) * 2, 1, -1)})
            e = o["emb"].reshape(len(chunk), 2, 2, -1)
            ae = o["act_emb"].reshape(len(chunk), 2, 1, -1)
            p = model.predict(e[:, :, 0].reshape(-1, 1, e.shape[-1]), ae.reshape(-1, 1, ae.shape[-1]))
            p = p.reshape(len(chunk), 2, -1)
            obs = e[:, 0, 1] - e[:, 1, 1]
            acc += float(((p[:, 0] - p[:, 1]) - obs).pow(2).mean()) * len(chunk)
            nb += len(chunk)
        l_diff = acc / nb

        # ---- action response: fixed states, sampled actions
        states = rng.choice(n - k - 1, size=a.n_states, replace=False)
        px = np.stack([f["pixels"][s] for s in states])
        x = prep(px).unsqueeze(1).to(dev)          # (S,1,3,H,W): JEPA.encode takes b,t,c,h,w
        o = model.encode({"pixels": x})
        z = o["emb"].to(dev)                      # (S,1,D)
        starts = rng.randint(0, len(act_all) - k - 1, size=(a.n_states, a.n_actions))
        blocks = np.zeros((a.n_states, a.n_actions, k * act_all.shape[1]), dtype=np.float32)
        for si in range(a.n_states):
            for ai in range(a.n_actions):
                st = int(starts[si, ai])
                blocks[si, ai] = np.concatenate([act_all[st + j] for j in range(k)])
        ac = torch.from_numpy(blocks)
        ac = ((ac - mu) / sd).to(dev)
        zz = z.expand(a.n_states, a.n_actions, -1).reshape(a.n_states * a.n_actions, 1, -1)
        aa = ac.reshape(a.n_states * a.n_actions, 1, -1)
        aa_emb = model.action_encoder(aa)          # predict takes embedded actions, not raw
        pr = model.predict(zz, aa_emb).reshape(a.n_states, a.n_actions, -1)
        deltas = pr - z                      # (S,A,D)
        var_across_actions = deltas.var(dim=1).mean(dim=-1)      # (S,)
        action_response = float(var_across_actions.mean())
        delta_spread = float(deltas.norm(dim=-1).mean())

        # ---- position probe on z
        probe_states = rng.choice(n - 1, size=4000, replace=False)
        px = np.stack([f["pixels"][s] for s in probe_states])
        x = prep(px).unsqueeze(1).to(dev)
        zs = []
        for i in range(0, len(x), 256):
            e = model.encode({"pixels": x[i:i + 256]})["emb"]
            zs.append(e.reshape(e.shape[0], -1))
        Z = torch.cat(zs).cpu().numpy()
        st = np.stack([f["state"][int(s)] for s in probe_states])
        Y = st[:, [2, 3]]  # block position
        tr = slice(0, 3000)
        te = slice(3000, None)
        A = np.concatenate([Z, np.ones((len(Z), 1))], 1)
        w, *_ = np.linalg.lstsq(A[tr], Y[tr], rcond=None)
        pred = A[te] @ w
        ss_res = ((Y[te] - pred) ** 2).sum(0)
        ss_tot = ((Y[te] - Y[te].mean(0)) ** 2).sum(0)
        pos_r2 = float(np.mean(1 - ss_res / ss_tot))

    res = {"ckpt": a.ckpt, "l_diff_fixed": l_diff, "action_response": action_response,
           "pred_delta_norm": delta_spread, "pos_r2": pos_r2, "n_pairs": int(len(pairs)),
           "n_states": a.n_states}
    print(json.dumps(res), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
