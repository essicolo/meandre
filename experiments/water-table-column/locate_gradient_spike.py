"""Localise un pic de gradient : quel bassin, quel jour. Usage : locate_gradient_spike.py <bassins.npz> <pic-itNNNN.pt> <prefix>"""
import sys, importlib.util, math
import numpy as np, pandas as pd, torch

from pathlib import Path
wt = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, wt)
spec = importlib.util.spec_from_file_location("f", wt + "/experiments/water-table-column/fit_hillslope.py")
f = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f)
from meandre.vertical.hillslope_column import HillslopeColumn, HillslopeConfig, HillslopeState

torch.set_default_dtype(torch.float64)
D = dict(np.load(sys.argv[1], allow_pickle=True))
sel = np.array([str(s).startswith(sys.argv[3]) for s in D["station_ids"]])
for k in ("station_ids", "attributes", "area_km2"):
    D[k] = D[k][sel]
for k in ("apport", "etp", "q_obs"):
    D[k] = D[k][:, sel]
dates = pd.DatetimeIndex(D["dates"])
ids = [str(s) for s in D["station_ids"]]
names = [str(c) for c in D["attribute_names"]]
attrs = {c: torch.tensor(D["attributes"][:, i]) for i, c in enumerate(names)}
attrs["area_km2"] = torch.tensor(D["area_km2"])
to_m3s = attrs["area_km2"] * 1000.0 / 86400.0
apport, etp, q_obs = (torch.tensor(D[k]) for k in ("apport", "etp", "q_obs"))
doy = torch.tensor(dates.dayofyear.to_numpy())
spin = np.flatnonzero(dates.year == 2000)
train = np.flatnonzero((dates >= "2001-01-01") & (dates <= "2002-12-31"))
scored = np.asarray(dates[train] >= "2002-01-01")
thr = []
for s in range(len(ids)):
    q = D["q_obs"][train, s]
    q = q[np.isfinite(q)]
    thr.append(float(np.quantile(q, 0.75)) if len(q) > 100 else float("inf"))
thr = torch.tensor(thr)
keep = torch.isfinite(thr)
model = f.BasinHillslope(attrs, set(), 30.0)
model.load_state_dict(torch.load(sys.argv[2]))
column = HillslopeColumn(model.params(), HillslopeConfig(), saturated_fraction_law=model.saturated_fraction_law(), stress_law=model.stress_law())
with torch.no_grad():
    state = column.initial_state(torch.full_like(column.p.fraction, 2.0))
    for _ in range(2):
        state, _ = column.run(state, apport[spin], etp[spin] * model.kc())
a, e = apport[train], etp[train]
M = torch.ones_like(e, requires_grad=True)
R = torch.ones_like(a, requires_grad=True)
end, out = column.run(HillslopeState(state.root_water, state.profile_water), a * R, e * model.kc() * M, keep_depth=True)
fw = model.a["f_water"] + model.a["impervious"]
runoff = torch.clamp((1.0 - fw) * (out["q_surface"] + out["q_base"]) + fw * a - model.a["f_water"] * e, min=0.0)
kernel = model.kernel()
K = kernel.shape[1]
padded = torch.cat([runoff.new_zeros(K - 1, runoff.shape[1]), runoff])
routed = sum(kernel[:, k] * padded[K - 1 - k:K - 1 - k + runoff.shape[0]] for k in range(K))
q_sim = routed * to_m3s
loss = f.training_loss(q_obs[train][scored][:, keep], q_sim[scored][:, keep], doy[train][scored], thr[keep])
loss.backward()
g = M.grad.abs()
gr = R.grad.abs()
print("perte", float(loss))
per_basin = g.sum(0)
order = torch.argsort(per_basin, descending=True)[:5]
for s in order.tolist():
    t = int(torch.argmax(g[:, s]))
    d = out["water_table_depth"][:, s]
    print(f"{ids[s]} gradient sur la demande {float(per_basin[s]):.3g} (pluie {float(gr[:, s].sum()):.3g}), jour max {dates[train][t].date()} {float(g[t, s]):.3g}, nappe ce jour {d[t].tolist()}, pente {float(attrs['slope'][s]):.4f}, roc {float(attrs['depth_to_bedrock_m'][s]):.2f} m, argile {float(attrs['f_clay'][s]):.2f}")
    top = torch.argsort(g[:, s], descending=True)[:8]
    print("   jours :", [(str(dates[train][i].date()), round(float(g[i, s]), 1)) for i in top.tolist()])
print("médiane des bassins", float(per_basin.median()))
