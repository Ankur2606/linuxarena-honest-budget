#!/usr/bin/env python3
"""Load the released quentinll/lewm-pusht weights into this library version.

Their checkpoint stores the ViT under Hugging Face BERT-style names
(encoder.encoder.layer.N.attention.attention.query) while stable-pretraining here expects
encoder.layers.N.attention.q_proj. This builds the mapping explicitly, loads with strict
checking, and reports leftovers on both sides. No evaluation is run until the model produces
sane latents.
"""
import json
import os
import re
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import torch
import hydra.utils
from omegaconf import OmegaConf

CKPT = "/root/.stable_worldmodel/checkpoints/lewm_pusht_official"

REN = {"query": "q_proj", "key": "k_proj", "value": "v_proj"}


def map_key(k):
    m = re.match(r"encoder\.encoder\.layer\.(\d+)\.attention\.attention\.(query|key|value)\.(weight|bias)$", k)
    if m:
        return f"encoder.layers.{m.group(1)}.attention.{REN[m.group(2)]}.{m.group(3)}"
    m = re.match(r"encoder\.encoder\.layer\.(\d+)\.attention\.output\.dense\.(weight|bias)$", k)
    if m:
        return f"encoder.layers.{m.group(1)}.attention.o_proj.{m.group(2)}"
    m = re.match(r"encoder\.encoder\.layer\.(\d+)\.intermediate\.dense\.(weight|bias)$", k)
    if m:
        return f"encoder.layers.{m.group(1)}.mlp.fc1.{m.group(2)}"
    m = re.match(r"encoder\.encoder\.layer\.(\d+)\.output\.dense\.(weight|bias)$", k)
    if m:
        return f"encoder.layers.{m.group(1)}.mlp.fc2.{m.group(2)}"
    m = re.match(r"encoder\.encoder\.layer\.(\d+)\.(layernorm_before|layernorm_after)\.(weight|bias)$", k)
    if m:
        return f"encoder.layers.{m.group(1)}.{m.group(2)}.{m.group(3)}"
    return k


def main():
    cfg = OmegaConf.create(json.load(open(f"{CKPT}/config.json")))
    model = hydra.utils.instantiate(cfg)
    model.eval()
    raw = torch.load(f"{CKPT}/weights.pt", map_location="cpu")
    if isinstance(raw, dict):
        for key in ("state_dict", "model", "weights"):
            if key in raw and isinstance(raw[key], dict):
                raw = raw[key]
                break
    theirs = {map_key(k): v for k, v in raw.items()}
    ours = model.state_dict()
    mine, got = set(ours), set(theirs)
    mapped = {k: theirs[k] for k in got & mine if theirs[k].shape == ours[k].shape}
    shape_bad = [k for k in got & mine if theirs[k].shape != ours[k].shape]
    missing = sorted(mine - got)
    extra = sorted(got - mine)
    print(f"their keys {len(raw)}, after mapping {len(got)}, ours {len(mine)}")
    print(f"mapped with matching shapes {len(mapped)}, shape mismatches {len(shape_bad)}")
    print(f"missing in theirs {len(missing)}: {missing[:8]}")
    print(f"left over in theirs {len(extra)}: {extra[:8]}")
    if shape_bad:
        print("shape mismatches:", shape_bad[:8])
    state = dict(ours)
    state.update(mapped)
    try:
        model.load_state_dict(state, strict=True)
        print("loaded strict=True")
    except RuntimeError as e:
        print("strict load failed:", str(e)[:400])
        return

    # sanity: latents from real frames, and the action response readout
    import stable_worldmodel as swm
    ds = swm.data.HDF5Dataset("pusht_expert_train", keys_to_cache=["action", "proprio", "state"],
                              cache_dir=swm.data.utils.get_cache_dir())
    chunk = ds.load_chunk(np.array([0]), np.array([0]), np.array([5]))
    px = chunk[0]["pixels"]
    if px.shape[1] == 3:
        px = px.permute(0, 2, 3, 1)                            # (T, H, W, 3)
    x = px.float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 1, 3)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 1, 3)
    x = ((x - mean) / std).permute(0, 3, 1, 2).unsqueeze(0)     # (1, T, 3, H, W)
    act = torch.zeros(1, x.shape[1], 10)
    with torch.no_grad():
        out = model.encode({"pixels": x, "action": act})
        emb = out["emb"]
        print("latent", tuple(emb.shape), "mean", round(float(emb.mean()), 3),
              "std", round(float(emb.std()), 3))
        z0 = emb[:, 0:1]
        enc_a = getattr(model, "action_encoder", None)
        if enc_a is None:
            raise SystemExit("no action_encoder attribute; cannot build action embeddings")
        deltas = []
        for j in range(16):
            aj = torch.zeros(1, 1, 10)
            aj[0, 0, j % 10] = 1.0
            p = model.predict(z0, enc_a(aj))
            deltas.append((p - z0).reshape(-1))
        d = torch.stack(deltas)
        print("action response (variance across 16 actions)",
              round(float(d.var(dim=0).mean()), 6))
        # write the remapped checkpoint so eval.py can load it by name
        out = "/root/.stable_worldmodel/checkpoints/lewm_pusht_remapped"
        os.makedirs(out, exist_ok=True)
        torch.save(model.state_dict(), f"{out}/weights.pt")
        import shutil
        shutil.copy(f"{CKPT}/config.json", f"{out}/config.json")
        print("wrote", out)


if __name__ == "__main__":
    main()
