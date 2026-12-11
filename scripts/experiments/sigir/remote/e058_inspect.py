"""E058-I: did the box <-> image attention learn anything, and what does each box look at?

Fits the arm on all TRAIN queries (same recipe as the cross-fit), then reports on TRAIN:
the learned sigma (x, y, box units), mu (direction) and gamma (content weight) per case;
the attention mass inside the box, within 2 box sizes and beyond; the correlation of the new
channel with the frozen body-crop cosine; and phi's first-layer weight norm per input channel.
Diagnostic only: nothing is selected from it.

Usage: E017_BANK=... E017_VIEWS=... E058_MAPS=... python e058_inspect.py '<arm json>' <out.json>
"""

import json
import sys

import numpy as np
import torch

import e042_lab as lab


@torch.no_grad()
def main():
    arm = json.loads(sys.argv[1])
    data = lab.Data(("train",))
    runs = data.runs["train"]
    everything = [torch.ones(len(r["base"]), dtype=torch.bool, device=lab.DEV) for r in runs]
    with torch.enable_grad():
        model, stats = lab.fit(data, runs, everything, arm)
    run = runs[0]
    cases = np.array(run["cases"])
    text = run["text"]
    views = data.views[text.clamp_min(0)][:, :2].float()
    sigma = (views @ model.b_sigma + model.b_sigma0).exp()[:, 0].cpu().numpy()  # Subject 1 (Q, 2)
    mu = (views @ model.b_mu)[:, 0].cpu().numpy()
    gamma = torch.nn.functional.softplus(views @ model.b_gamma + model.b_gamma0)[:, 0].cpu().numpy()
    out = {"params": {"sigma0": model.b_sigma0.exp().tolist(), "gamma0": float(torch.nn.functional.softplus(model.b_gamma0)),
                      "|b_mu|": float(model.b_mu.norm()), "|b_sigma|": float(model.b_sigma.norm()), "|b_gamma|": float(model.b_gamma.norm())},
           "phi first-layer |w| per input": model.phi[0].weight.norm(dim=0).tolist(), "by case": {}}  # fmt: skip
    # attention mass and channel correlation on a sample of queries
    mass = {c: [] for c in lab.CASES}
    corr = {c: [] for c in lab.CASES}
    alive = (text >= 0).cpu().numpy()
    for case in lab.CASES:
        use = np.nonzero((cases == case) & alive)[0][:64]
        pick = torch.tensor(use, device=lab.DEV)
        B, m = len(pick), run["base"].shape[1]
        lo, hi = run["q_ptr"][pick], run["q_ptr"][pick + 1]
        lengths = hi - lo
        within = torch.arange(int(lengths.sum()), device=lab.DEV) - torch.repeat_interleave(torch.cumsum(lengths, 0) - lengths, lengths)
        index = torch.repeat_interleave(lo, lengths) + within
        rows = run["rows"][index].long()
        owner = torch.repeat_interleave(torch.arange(B, device=lab.DEV), lengths)
        local = owner * m + (run["seg"][index].long() - pick[owner] * m)
        maps = run["maps"][pick.cpu()].to(lab.DEV).permute(0, 2, 1, 3).reshape(B * m, 2, -1)[local][:, 0].float()  # Subject 1
        box = data.geom[rows]
        centre, size = (box[:, :2] + box[:, 2:]) / 2, (box[:, 2:] - box[:, :2]).clamp_min(0.5)
        v = views[pick][:, 0]
        s_ = (v @ model.b_sigma + model.b_sigma0).exp()[owner]
        m_ = (v @ model.b_mu)[owner]
        g_ = torch.nn.functional.softplus(v @ model.b_gamma + model.b_gamma0)[owner]
        d = (data.patch_xy[None] - centre[:, None]) / size[:, None]  # (N, P, 2)
        logit = g_[:, None] * maps
        if not arm["bii"].get("global"):
            logit = logit - 0.5 * (((d - m_[:, None]) / s_[:, None]) ** 2).sum(-1)
        a = logit.softmax(-1)
        r = d.abs().amax(-1)  # Chebyshev radius in box units (0.5 = box edge)
        mass[case] = [float((a * (r <= 0.5)).sum(-1).mean()), float((a * ((r > 0.5) & (r <= 2))).sum(-1).mean()), float((a * (r > 2)).sum(-1).mean())]
        e = (a * maps).sum(-1)
        crop = (data.body[rows].float() @ v.T).gather(1, owner[:, None])[:, 0]
        corr[case] = float(torch.corrcoef(torch.stack((e, crop)))[0, 1])
    for case in lab.CASES:
        use = (cases == case) & alive
        out["by case"][case] = {
            "sigma (x, y)": np.round(sigma[use].mean(0), 3).tolist(),
            "mu (x, y)": np.round(mu[use].mean(0), 3).tolist(),
            "|mu|": round(float(np.linalg.norm(mu[use], axis=1).mean()), 3),
            "gamma": round(float(gamma[use].mean()), 3),
            "attention mass in box / to 2 box sizes / beyond": np.round(mass[case], 3).tolist(),
            "corr(e, body crop cos)": round(corr[case], 3),
        }
    print(json.dumps(out, indent=1), flush=True)
    with open(sys.argv[2], "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
