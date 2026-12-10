import sys
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from v60_flow_rl import FlowBrewEnv
from v60_flow_rl.baselines import ConstantFlow, PIBaseline
from v60_flow_rl.config import EnvConfig
from v60_flow_rl.env import OBS_IDX

torch.set_num_threads(1)
poopcfg = EnvConfig(t_max=300.0)


class PoopMLP(nn.Module):
    def __init__(self, s_size=18, a_size=1, fc1_units=128, fc2_units=128):
        super(PoopMLP, self).__init__()
        self.fc1 = nn.Linear(s_size, fc1_units)
        self.fc2 = nn.Linear(fc1_units, fc2_units)
        self.fc3 = nn.Linear(fc2_units, a_size)
        self.pooplog = nn.Parameter(torch.zeros(1, a_size))

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return F.tanh(x)


class PoopLSTM(nn.Module):
    def __init__(self, s_size=18, a_size=1, fc1_units=128):
        super(PoopLSTM, self).__init__()
        self.fc1 = nn.Linear(s_size, fc1_units)
        self.poopstm = nn.LSTM(fc1_units, 64, batch_first=True)
        self.fc3 = nn.Linear(64, a_size)
        self.pooplog = nn.Parameter(torch.zeros(1, a_size))

    def forward(self, state, hidden):
        x = F.relu(self.fc1(state))
        x, hidden = self.poopstm(x, hidden)
        x = self.fc3(x)
        return F.tanh(x), hidden


class PoopPolicy:
    def __init__(self, poopfile):
        poopweights = torch.load(poopfile, map_location="cpu", weights_only=True)
        self.lstm = False
        for poopkey in poopweights:
            if "poopstm" in poopkey:
                self.lstm = True
        if self.lstm:
            self.brain = PoopLSTM()
        else:
            self.brain = PoopMLP()
        self.brain.load_state_dict(poopweights)
        self.brain.eval()
        self.hidden = None

    def reset(self):
        self.hidden = None

    def __call__(self, state):
        with torch.no_grad():
            if self.lstm:
                poopstate = torch.from_numpy(state).float().unsqueeze(0).unsqueeze(0)
                poopmean, self.hidden = self.brain(poopstate, self.hidden)
            else:
                poopstate = torch.from_numpy(state).float().unsqueeze(0)
                poopmean = self.brain(poopstate)
        return (poopmean.view(-1).numpy() + 1) * 3


def poopmaker(poopname):
    if poopname == "PI60":
        return PIBaseline(target=60.0)
    if poopname == "PI30":
        return PIBaseline(target=30.0)
    if poopname == "const3.5":
        return ConstantFlow(3.5)
    return PoopPolicy(poopfolder + "/" + poopname + "_polpol.pt")


def poopisode(poopenv, poolicy, poopseed):
    state, info = poopenv.reset(seed=poopseed)
    poolicy.reset()
    done = False
    poopreturn = 0.0
    poopclogmax = 1.0
    poopjumps = []
    poopprev = None
    while not done:
        poopaction = poolicy(state)
        poopq = float(np.clip(np.asarray(poopaction).reshape(-1)[0], 0.0, 6.0))
        if state[OBS_IDX["in_rest"]] < 0.5:
            if poopprev is not None:
                poopjumps.append(abs(poopq - poopprev))
            poopprev = poopq
        state, reward, terminated, truncated, info = poopenv.step(poopaction)
        poopreturn += reward
        poopclogmax = max(poopclogmax, info["R_ratio"])
        if terminated or truncated:
            done = True
    poopsmooth = 0.0
    if len(poopjumps) > 0:
        poopsmooth = float(np.mean(poopjumps))
    return [poopreturn, info["outcome"] == "success", info["t"], info["guard_trips"],
            info["pump_toggles"], poopsmooth, info["grind_um"], poopclogmax, info["outcome"]]


def poopjob(poopargs):
    poopname, poopctrl = poopargs
    if poopstress == "prevent":
        poopenv = FlowBrewEnv(flow_ctrl=poopctrl, cfg=poopcfg, grind_um=poopgrindfix, clog_mode=poopclogfix)
    elif poopstress:
        poopenv = FlowBrewEnv(flow_ctrl=poopctrl, cfg=poopcfg, grind_um=650.0, clog_mode="events", pump_gain=0.88)
    else:
        poopenv = FlowBrewEnv(flow_ctrl=poopctrl, cfg=poopcfg)
    poolicy = poopmaker(poopname)
    poopout = []
    for poop in range(poopeps):
        poopout.append(poopisode(poopenv, poolicy, 20000 + poop))
    return poopname, poopctrl, poopout


poopfolder = sys.argv[1] if len(sys.argv) > 1 else "."
poopeps = int(sys.argv[2]) if len(sys.argv) > 2 else 150
poopstress = False
if len(sys.argv) > 3:
    poopstress = sys.argv[3]
poopclogfix = sys.argv[4] if len(sys.argv) > 4 else "agitation"
poopgrindfix = float(sys.argv[5]) if len(sys.argv) > 5 else 600.0

poopgroups = {
    "MLP (full)": [("ppo_clip_seed1_full", "full"), ("ppo_clip_seed2_full", "full"), ("ppo_clip_seed3_full", "full")],
    "LSTM (full)": [("lstm_clip_seed1_full", "full"), ("lstm_clip_seed2_full", "full"), ("lstm_clip_seed3_full", "full")],
    "LSTM (none)": [("lstm_clip_seed1_none", "none"), ("lstm_clip_seed2_none", "none"), ("lstm_clip_seed3_none", "none")],
    "MLP clog-rew": [("mlpclog_clip_seed1_full", "full"), ("mlpclog_clip_seed2_full", "full"), ("mlpclog_clip_seed3_full", "full")],
    "LSTM clog-rew": [("lstmclog_clip_seed1_full", "full"), ("lstmclog_clip_seed2_full", "full"), ("lstmclog_clip_seed3_full", "full")],
    "PI60 (full)": [("PI60", "full")],
    "PI30 (full)": [("PI30", "full")],
    "PI60 (none)": [("PI60", "none")],
    "const 3.5 (full)": [("const3.5", "full")],
}


def poopmeanstd(poopvalues):
    poopmean = 0
    for poop in range(len(poopvalues)):
        poopmean += poopvalues[poop]
    poopmean /= len(poopvalues)
    poopvariance = 0
    for poop in range(len(poopvalues)):
        poopvariance += (poopvalues[poop] - poopmean) ** 2
    poopvariance /= len(poopvalues)
    return poopmean, poopvariance ** 0.5


if __name__ == "__main__":
    import os
    poopjobs = []
    for poopgroup in poopgroups:
        poopkeep = []
        for poopname, poopctrl in poopgroups[poopgroup]:
            if poopname in ("PI60", "PI30", "const3.5") or os.path.exists(poopfolder + "/" + poopname + "_polpol.pt"):
                poopkeep.append((poopname, poopctrl))
                poopjobs.append((poopname, poopctrl))
        poopgroups[poopgroup] = poopkeep

    with Pool(2) as poopool:
        poopresults = poopool.map(poopjob, poopjobs)
    poopbig = {}
    for poopname, poopctrl, poopout in poopresults:
        poopbig[(poopname, poopctrl)] = np.array([poop[:8] for poop in poopout], dtype=float)

    poopanyone = np.zeros(poopeps, dtype=bool)
    for poopkey in poopbig:
        poopanyone = poopanyone | (poopbig[poopkey][:, 1] > 0.5)

    print(poopeps, "fixed episodes (seeds 20000 to", 20000 + poopeps - 1, "), same for every policy")
    print(int(poopeps - poopanyone.sum()), "of them are impossible (no policy here finishes them)")
    print("")
    print("policy | seeds | return all | return possible | success all % | success possible % | brew time s | guard trips | smoothness | peak clog R/R0")
    for poopgroup in poopgroups:
        if len(poopgroups[poopgroup]) == 0:
            continue
        poopstats = []
        for poopname, poopctrl in poopgroups[poopgroup]:
            poopa = poopbig[(poopname, poopctrl)]
            poopwin = poopa[:, 1] > 0.5
            pooptsucc = np.nan
            if poopwin.any():
                pooptsucc = poopa[poopwin, 2].mean()
            poopstats.append([poopa[:, 0].mean(), poopa[poopanyone, 0].mean(), 100 * poopa[:, 1].mean(),
                              100 * poopa[poopanyone, 1].mean(), pooptsucc, poopa[:, 3].mean(), poopa[:, 5].mean(),
                              poopa[:, 7].mean()])
        poopline = poopgroup + " | " + str(len(poopstats))
        for poopcol, poopdigits, poopwithstd in [(0, 1, True), (1, 1, True), (2, 1, True), (3, 1, True),
                                                  (4, 0, True), (5, 2, False), (6, 2, False), (7, 2, False)]:
            poopvalues = []
            for poop in range(len(poopstats)):
                poopvalues.append(poopstats[poop][poopcol])
            poopm, poops = poopmeanstd(poopvalues)
            if poopdigits == 0:
                poopline += " | " + str(round(poopm))
            else:
                poopline += " | " + str(round(poopm, poopdigits))
            if poopwithstd and len(poopstats) > 1:
                if poopdigits == 0:
                    poopline += " +- " + str(round(poops))
                else:
                    poopline += " +- " + str(round(poops, poopdigits))
        print(poopline)

    if len(sys.argv) <= 3:
        poopgrind = poopbig[poopjobs[0]][:, 6]
        print("")
        print("success % by grind (all episodes): policy | 400-550 | 550-700 | 700-850 | 850-1000 um")
        poopbins = [(400, 550), (550, 700), (700, 850), (850, 1001)]
        for poopgroup in poopgroups:
            if len(poopgroups[poopgroup]) == 0:
                continue
            poopline = poopgroup
            for lo, hi in poopbins:
                poopin = (poopgrind >= lo) & (poopgrind < hi)
                poopvals = []
                for poopkey in poopgroups[poopgroup]:
                    poopvals.append(100 * poopbig[poopkey][poopin, 1].mean())
                poopline += " | " + str(round(poopmeanstd(poopvals)[0]))
            print(poopline)
    np.save("compare_results.npy", {"groups": poopgroups, "raw": poopbig, "possible": poopanyone}, allow_pickle=True)
