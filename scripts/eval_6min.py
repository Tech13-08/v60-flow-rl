import os
import sys
from multiprocessing import Pool

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from v60_flow_rl import FlowBrewEnv
from v60_flow_rl.baselines import ConstantFlow, PIBaseline
from v60_flow_rl.config import EnvConfig
from v60_flow_rl.env import OBS_IDX

torch.set_num_threads(1)
poopfolder = sys.argv[1] if len(sys.argv) > 1 else "."
pooptmax = 360.0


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
    def __init__(self, poopname):
        poopweights = torch.load(os.path.join(poopfolder, poopname + "_polpol.pt"), map_location="cpu", weights_only=True)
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
        self.pooptimescale = pooptmax / 300.0
        if poopname.startswith("lstm6min"):
            self.pooptimescale = 1.0
        self.hidden = None

    def reset(self):
        self.hidden = None

    def __call__(self, state):
        poopstate = state.copy()
        poopstate[0] = poopstate[0] * self.pooptimescale
        with torch.no_grad():
            if self.lstm:
                pooptensor = torch.from_numpy(poopstate).float().unsqueeze(0).unsqueeze(0)
                poopmean, self.hidden = self.brain(pooptensor, self.hidden)
            else:
                pooptensor = torch.from_numpy(poopstate).float().unsqueeze(0)
                poopmean = self.brain(pooptensor)
        return (poopmean.view(-1).numpy() + 1) * 3


def poopmaker(poopname):
    if poopname.startswith("PI"):
        return PIBaseline(target=float(poopname[2:]))
    if poopname.startswith("const"):
        return ConstantFlow(float(poopname[5:]))
    return PoopPolicy(poopname)


def poopisode(poopenv, poolicy, poopseed):
    state, info = poopenv.reset(seed=poopseed)
    poolicy.reset()
    done = False
    poopreturn = 0.0
    poopclogmax = 1.0
    poopflows = []
    pooppools = []
    while not done:
        poopaction = poolicy(state)
        poopq = float(np.clip(np.asarray(poopaction).reshape(-1)[0], 0.0, 6.0))
        if state[OBS_IDX["in_rest"]] < 0.5 and info["M_deliv"] < 249.0 and info["t"] > 45.0:
            poopflows.append(poopq)
            pooppools.append(info["m_free"])
        state, reward, terminated, truncated, info = poopenv.step(poopaction)
        poopreturn += reward
        poopclogmax = max(poopclogmax, info["R_ratio"])
        if terminated or truncated:
            done = True
    poopflow = np.nan
    poopool = np.nan
    if len(poopflows) > 0:
        poopflow = np.mean(poopflows)
        poopool = np.mean(pooppools)
    return [info["outcome"] == "success", info["t"], poopclogmax, info["guard_trips"], poopreturn,
            info["grind_um"], poopflow, poopool]


pooptests = {
    "random": ({}, 100),
    "agitation": ({"grind_um": 600.0, "clog_mode": "agitation"}, 40),
    "head": ({"grind_um": 600.0, "clog_mode": "head"}, 40),
    "stress": ({"grind_um": 650.0, "clog_mode": "events", "pump_gain": 0.88}, 40),
}


def pooprun(poopname, pooptest, poopextra=None, poopn=None, poopseed0=20000):
    poopkw = {}
    poopcount = 0
    if pooptest in pooptests:
        poopkw = dict(pooptests[pooptest][0])
        poopcount = pooptests[pooptest][1]
    if poopextra is not None:
        poopkw.update(poopextra)
    if poopn is not None:
        poopcount = poopn
    poopenv = FlowBrewEnv(flow_ctrl="full", cfg=EnvConfig(t_max=pooptmax), **poopkw)
    poolicy = poopmaker(poopname)
    poopout = []
    for poop in range(poopcount):
        poopout.append(poopisode(poopenv, poolicy, poopseed0 + poop))
    return np.array(poopout, dtype=float)


def poopjobmain(poopname):
    poopout = {}
    for pooptest in pooptests:
        poopout[pooptest] = pooprun(poopname, pooptest)
    return poopname, poopout


def poopjobsweep(poopname):
    poopout = {}
    for pooptest in ["random", "agitation", "head"]:
        poopout[pooptest] = pooprun(poopname, pooptest)
    return poopname, poopout


poopgrinds = [450, 550, 650, 750, 850, 950]


def poopjobgrind(poopname):
    poopout = {}
    for poopgrind in poopgrinds:
        poopout[poopgrind] = pooprun(poopname, "grind", poopextra={"grind_um": float(poopgrind)}, poopn=10, poopseed0=30000)
    return poopname, poopout


def poopseeds(poopprefix):
    poopkeep = []
    for poopseed in [1, 2, 3]:
        poopname = poopprefix + "_clip_seed" + str(poopseed) + "_full"
        if os.path.exists(os.path.join(poopfolder, poopname + "_polpol.pt")):
            poopkeep.append(poopname)
    return poopkeep


poopgroups = {
    "PI60": ["PI60"],
    "PI30": ["PI30"],
    "constant 3.5 g/s": ["const3.5"],
    "MLP (orig. reward)": poopseeds("ppo"),
    "LSTM (clog reward)": poopseeds("lstmclog"),
    "LSTM (clog reward, 6-min trained)": poopseeds("lstm6min"),
}
poopsweep = ["PI10", "PI15", "PI20", "PI30", "PI45", "PI60", "PI90", "const1.5", "const2.0", "const2.5", "const3.5"]
poopcolors = {"PI60": "dimgray", "PI30": "darkgray", "constant 3.5 g/s": "lightgray", "MLP (orig. reward)": "tab:blue",
              "LSTM (clog reward)": "tab:red", "LSTM (clog reward, 6-min trained)": "lightcoral"}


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


def poopossible(poopmain, pooptest):
    poopok = np.zeros(pooptests[pooptest][1], dtype=bool)
    for poopname in poopmain:
        poopok = poopok | (poopmain[poopname][pooptest][:, 0] > 0.5)
    return poopok


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    poopnames = []
    for poopgroup in poopgroups:
        for poopname in poopgroups[poopgroup]:
            poopnames.append(poopname)
    poopsweepnames = []
    for poopname in poopsweep:
        if poopname not in poopnames:
            poopsweepnames.append(poopname)
    poopgrindnames = ["PI60"] + poopgroups["MLP (orig. reward)"] + poopgroups["LSTM (clog reward)"]

    with Pool(2) as poopool:
        poopmain = dict(poopool.map(poopjobmain, poopnames))
        poopsweepres = dict(poopool.map(poopjobsweep, poopsweepnames))
        poopgrindres = dict(poopool.map(poopjobgrind, poopgrindnames))
    for poopname in poopsweep:
        if poopname in poopmain:
            poopsweepres[poopname] = {}
            for pooptest in ["random", "agitation", "head"]:
                poopsweepres[poopname][pooptest] = poopmain[poopname][pooptest]

    pooplines = []
    poopsummary = {}
    for pooptest in pooptests:
        poopok = poopossible(poopmain, pooptest)
        pooplines.append("")
        pooplines.append("=== " + pooptest + ": " + str(pooptests[pooptest][1]) + " fixed episodes, "
                         + str(int((~poopok).sum())) + " impossible for every policy, 6 min limit")
        pooplines.append("policy | seeds | success on possible % | extra clog (peak R/R0 - 1) | brew time s | guard trips")
        for poopgroup in poopgroups:
            if len(poopgroups[poopgroup]) == 0:
                continue
            poopsucc = []
            poopclog = []
            pooptime = []
            pooptrips = []
            for poopname in poopgroups[poopgroup]:
                poopa = poopmain[poopname][pooptest]
                poopwin = poopa[:, 0] > 0.5
                poopsucc.append(100 * poopa[poopok, 0].mean())
                poopclog.append(poopa[:, 2].mean() - 1)
                pooptime.append(poopa[poopwin, 1].mean())
                pooptrips.append(poopa[:, 3].mean())
            poopsm, poopss = poopmeanstd(poopsucc)
            poopcm, poopcs = poopmeanstd(poopclog)
            pooptm, poopts = poopmeanstd(pooptime)
            pooprm, _ = poopmeanstd(pooptrips)
            poopsummary[(poopgroup, pooptest)] = [poopsm, poopss, poopcm, poopcs, pooptm, poopts]
            pooplines.append(poopgroup + " | " + str(len(poopgroups[poopgroup])) + " | " + str(round(poopsm, 1)) + " +- "
                             + str(round(poopss, 1)) + " | " + str(round(poopcm, 2)) + " +- " + str(round(poopcs, 2)) + " | "
                             + str(round(pooptm)) + " +- " + str(round(poopts)) + " | " + str(round(pooprm, 2)))

    pooplines.append("")
    pooplines.append("=== PI / constant flow sweep, same episodes: name | success on possible % | extra clog | brew time s")
    for pooptest in ["random", "agitation", "head"]:
        poopok = poopossible(poopmain, pooptest)
        pooplines.append("-- " + pooptest)
        for poopname in poopsweep:
            poopa = poopsweepres[poopname][pooptest]
            pooplines.append(poopname + " | " + str(round(100 * poopa[poopok, 0].mean(), 1)) + " | "
                             + str(round(poopa[:, 2].mean() - 1, 2)) + " | " + str(round(poopa[poopa[:, 0] > 0.5, 1].mean())))

    pooplines.append("")
    pooplines.append("=== pouring vs grind, 10 episodes per grind: grind | mean pour flow g/s | pooled water g | success %")
    poopgrindgroups = {"PI60": ["PI60"], "MLP (orig. reward)": poopgroups["MLP (orig. reward)"],
                       "LSTM (clog reward)": poopgroups["LSTM (clog reward)"]}
    poopgrindsummary = {}
    for poopgroup in poopgrindgroups:
        pooplines.append("-- " + poopgroup)
        poopflow = []
        poopool = []
        poopsucc = []
        for poopgrind in poopgrinds:
            poopf = []
            poopp = []
            poops = []
            for poopname in poopgrindgroups[poopgroup]:
                poopf.append(np.nanmean(poopgrindres[poopname][poopgrind][:, 6]))
                poopp.append(np.nanmean(poopgrindres[poopname][poopgrind][:, 7]))
                poops.append(100 * poopgrindres[poopname][poopgrind][:, 0].mean())
            poopflow.append(poopmeanstd(poopf)[0])
            poopool.append(poopmeanstd(poopp)[0])
            poopsucc.append(poopmeanstd(poops)[0])
            pooplines.append(str(poopgrind) + " | " + str(round(poopflow[-1], 2)) + " | " + str(round(poopool[-1]))
                             + " | " + str(round(poopsucc[-1])))
        poopgrindsummary[poopgroup] = [poopflow, poopool, poopsucc]

    for poopline in pooplines:
        print(poopline)
    with open("results_6min.txt", "w") as poopfile:
        for poopline in pooplines:
            poopfile.write(poopline + "\n")

    poopshow = []
    for poopgroup in poopgroups:
        if len(poopgroups[poopgroup]) > 0:
            poopshow.append(poopgroup)
    poopx = np.arange(len(pooptests))
    poopwidth = 0.8 / len(poopshow)
    pooptestlabels = ["random mix", "agitation clogs 600um", "head clogs 600um", "sudden clog + weak pump"]

    plt.figure(figsize=(10, 5))
    for poop in range(len(poopshow)):
        poopgroup = poopshow[poop]
        poopheights = []
        poopbars = []
        for pooptest in pooptests:
            poopheights.append(poopsummary[(poopgroup, pooptest)][2])
            poopbars.append(poopsummary[(poopgroup, pooptest)][3])
        plt.bar(poopx + (poop - len(poopshow) / 2 + 0.5) * poopwidth, poopheights, poopwidth, yerr=poopbars,
                color=poopcolors[poopgroup], label=poopgroup, capsize=2)
    plt.xticks(poopx, pooptestlabels)
    plt.ylabel("extra clogging (peak R/R0 - 1)")
    plt.title("Clogging during the brew, 6 min limit (lower is better, mean +- std over seeds)")
    plt.legend(fontsize=8)
    plt.savefig("figures/fig_6min_clog.png")

    plt.figure(figsize=(10, 5))
    for poop in range(len(poopshow)):
        poopgroup = poopshow[poop]
        poopheights = []
        poopbars = []
        for pooptest in pooptests:
            poopheights.append(poopsummary[(poopgroup, pooptest)][0])
            poopbars.append(poopsummary[(poopgroup, pooptest)][1])
        plt.bar(poopx + (poop - len(poopshow) / 2 + 0.5) * poopwidth, poopheights, poopwidth, yerr=poopbars,
                color=poopcolors[poopgroup], label=poopgroup, capsize=2)
    plt.xticks(poopx, pooptestlabels)
    plt.ylim(85, 101)
    plt.ylabel("success on possible episodes (%)")
    plt.title("Success rate, 6 min limit (mean +- std over seeds)")
    plt.legend(fontsize=8, loc="lower left")
    plt.savefig("figures/fig_6min_success.png")

    pooptitles = {"random": "Random mix", "agitation": "Agitation clogs, 600 um", "head": "Head clogs, 600 um"}
    for pooptest in ["random", "agitation", "head"]:
        poopok = poopossible(poopmain, pooptest)
        plt.figure(figsize=(7, 5))
        for poopfamily, poopcolor, poopmarker, poopfamilylabel in [("PI", "gray", "o-", "PI (excess water setpoint, g)"),
                                                                   ("const", "tab:green", "s-", "constant flow (g/s)")]:
            poopxs = []
            poopys = []
            pooptags = []
            for poopname in poopsweep:
                if poopname.startswith(poopfamily):
                    poopa = poopsweepres[poopname][pooptest]
                    poopxs.append(poopa[poopa[:, 0] > 0.5, 1].mean())
                    poopys.append(poopa[:, 2].mean() - 1)
                    pooptag = poopname.replace("const", "").replace("PI", "")
                    poopsr = 100 * poopa[poopok, 0].mean()
                    if poopsr < 99.9:
                        pooptag = pooptag + " (" + str(round(poopsr)) + "%)"
                    pooptags.append(pooptag)
            plt.plot(poopxs, poopys, poopmarker, color=poopcolor, label=poopfamilylabel)
            for poop in range(len(poopxs)):
                plt.annotate(pooptags[poop], (poopxs[poop], poopys[poop]), fontsize=7, xytext=(3, 3), textcoords="offset points")
        for poopgroup, poopcolor in [("MLP (orig. reward)", "tab:blue"), ("LSTM (clog reward)", "tab:red")]:
            if len(poopgroups[poopgroup]) > 0:
                poops = poopsummary[(poopgroup, pooptest)]
                plt.plot(poops[4], poops[2], "*", markersize=16, color=poopcolor,
                         label=poopgroup + " (" + str(round(poops[0])) + "% success)")
        plt.xlabel("brew time of successful brews (s)")
        plt.ylabel("extra clogging (peak R/R0 - 1)")
        plt.title("Clogging vs brew time: " + pooptitles[pooptest] + ", 6 min limit")
        plt.legend(fontsize=7)
        plt.savefig("figures/fig_tradeoff_" + pooptest + ".png")

    for poopk, pooptitle, poopylabel, poopfile in [(0, "Pour rate vs grind", "mean pour rate after bloom (g/s)", "fig_grind_flow.png"), (1, "Water pooled on the bed vs grind", "mean pooled water (g)", "fig_grind_pool.png"), (2, "Success rate vs grind, 6 min limit", "success (%)", "fig_grind_success.png")]:
        plt.figure()
        for poopgroup, poopcolor in [("PI60", "gray"), ("MLP (orig. reward)", "tab:blue"), ("LSTM (clog reward)", "tab:red")]:
            plt.plot(poopgrinds, poopgrindsummary[poopgroup][poopk], "o-", color=poopcolor, label=poopgroup)
        plt.xlabel("grind size (um), finer to the left")
        plt.ylabel(poopylabel)
        plt.title(pooptitle)
        plt.legend()
        plt.savefig("figures/" + poopfile)
    print("saved results_6min.txt and figures")
