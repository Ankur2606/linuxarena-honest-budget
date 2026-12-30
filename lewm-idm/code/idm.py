"""Inverse-dynamics head, as published in SLIM (arXiv 2610.03137), Section 4.

A shared 3-layer MLP of width 256 predicts the frameskip-packed action block from a pair of
latents. It is applied twice per batch with the same weights:

  L_enc  = || h(z_t, z_{t+1}) - a_t ||^2                     (Eq. 2, gradient into the encoder)
  L_pred = || h(sg(z_t), z_hat_{t+1}) - a_t ||^2             (Eq. 3, gradient into the predictor)

with L = L_pred + lambda_sigreg * L_sigreg + alpha_inv * L_enc + alpha_pid * L_pred. The head is
discarded at test time, so planning uses exactly the vanilla LeWM modules.

A2-JEPA (arXiv 2612.28528) uses only the encoder pair, Eq. 2, and says so explicitly: "We do not
use the predicted embedding Z_hat_{t+1}, because the predictor already receives A_t as input and
could simply pass it on."
"""
import torch
import torch.nn as nn


class IDMHead(nn.Module):
    """3-layer MLP, width 256 by default, from a latent pair to the action block."""

    def __init__(self, latent_dim, act_dim, width=256, depth=3):
        super().__init__()
        layers, d = [], int(latent_dim) * 2
        for _ in range(max(1, depth - 1)):
            layers += [nn.Linear(d, width), nn.SiLU()]
            d = width
        layers += [nn.Linear(d, act_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, z0, z1):
        return self.net(torch.cat([z0, z1], dim=-1))


def idm_losses(head, emb, pred, action, alpha_inv=1.0, alpha_pid=1.0):
    """SLIM Eq. 2 and Eq. 3 on a (B, T, D) embedding and its (B, P, D) prediction.

    emb[:, i] is the latent of observation i, action[:, i] the action block that follows it.
    pred[:, j] predicts the latent of observation T - P + j, produced from emb[:, T - P + j - 1].
    """
    B, T, D = emb.shape
    A = action.shape[-1]
    zero = emb.new_zeros(())
    l_enc = zero
    if alpha_inv and T > 1:
        n = T - 1
        z0 = emb[:, :n].reshape(-1, D)
        z1 = emb[:, 1:n + 1].reshape(-1, D)
        a = action[:, :n].reshape(-1, A)
        l_enc = (head(z0, z1) - a).pow(2).mean()
    l_pid = zero
    P = pred.shape[1]
    if alpha_pid and P > 0 and T - P - 1 >= 0:
        s = T - P
        z0 = emb[:, s - 1:T - 1].reshape(-1, D).detach()
        z1 = pred.reshape(-1, D)
        a = action[:, s - 1:T - 1].reshape(-1, A)
        l_pid = (head(z0, z1) - a).pow(2).mean()
    return alpha_inv * l_enc + alpha_pid * l_pid, l_enc, l_pid
