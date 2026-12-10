import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

poopfolder = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs("figures", exist_ok=True)

poopgroups = {
    "MLP (orig. reward)": ["ppo_clip_seed1_full", "ppo_clip_seed2_full", "ppo_clip_seed3_full"],
    "LSTM (orig. reward)": ["lstm_clip_seed1_full", "lstm_clip_seed2_full", "lstm_clip_seed3_full"],
    "LSTM controller off": ["lstm_clip_seed1_none", "lstm_clip_seed2_none", "lstm_clip_seed3_none"],
    "MLP (clog reward)": ["mlpclog_clip_seed1_full", "mlpclog_clip_seed2_full", "mlpclog_clip_seed3_full"],
    "LSTM (clog reward)": ["lstmclog_clip_seed1_full", "lstmclog_clip_seed2_full", "lstmclog_clip_seed3_full"],
    "LSTM (clog reward, 6 min)": ["lstm6min_clip_seed1_full", "lstm6min_clip_seed2_full", "lstm6min_clip_seed3_full"],
}
poopsmooth = 10
poopgrid = np.arange(10000, 1000001, 10000)


def poopsmoother(poopy):
    poopout = []
    for poop in range(len(poopy)):
        poopstart = max(0, poop - poopsmooth + 1)
        poopsum = 0.0
        for peepee in range(poopstart, poop + 1):
            poopsum += poopy[peepee]
        poopout.append(poopsum / (poop - poopstart + 1))
    return np.array(poopout)


def poopcurve(poopgroup, poopcol):
    poopscores = []
    for poopname in poopgroups[poopgroup]:
        poopfile = os.path.join(poopfolder, poopname + ".npy")
        if not os.path.exists(poopfile):
            continue
        current_poop = np.load(poopfile)
        if current_poop.shape[0] < 50:
            continue
        poopscores.append(np.interp(poopgrid, current_poop[:, 0], poopsmoother(current_poop[:, poopcol])))
    if len(poopscores) == 0:
        return
    poopoo = np.array(poopscores)

    mean1 = 0
    for poop in range(len(poopoo)):
        mean1 += poopoo[poop]
    mean1 /= len(poopoo)

    variance1 = 0
    for poop in range(len(poopoo)):
        variance1 += ((poopoo[poop] - mean1) ** 2)
    variance1 /= len(poopoo)
    std1 = variance1 ** 0.5

    plt.plot(poopgrid, mean1, label=poopgroup + ", " + str(len(poopoo)) + " seeds")
    plt.fill_between(poopgrid, mean1 - std1, mean1 + std1, alpha=0.3)


plt.figure()
for poopgroup in poopgroups:
    poopcurve(poopgroup, 7)
plt.xlabel("Training steps")
plt.ylabel("Eval success rate")
plt.title("Success rate during training, mean +- std over seeds")
plt.legend(fontsize=7)
plt.savefig("figures/fig_learning_success.png")

plt.figure()
for poopgroup in poopgroups:
    poopcurve(poopgroup, 8)
plt.xlabel("Training steps")
plt.ylabel("Eval episode time (s)")
plt.title("Episode time during training, mean +- std over seeds")
plt.legend(fontsize=7)
plt.savefig("figures/fig_learning_time.png")

plt.figure()
for poopgroup in ["MLP (orig. reward)", "LSTM (orig. reward)", "LSTM controller off"]:
    poopcurve(poopgroup, 3)
plt.xlabel("Training steps")
plt.ylabel("Eval return")
plt.title("Return during training, original reward (w_clog 0.02)")
plt.legend(fontsize=7)
plt.savefig("figures/fig_learning_return_orig.png")

plt.figure()
for poopgroup in ["MLP (clog reward)", "LSTM (clog reward)", "LSTM (clog reward, 6 min)"]:
    poopcurve(poopgroup, 3)
plt.xlabel("Training steps")
plt.ylabel("Eval return")
plt.title("Return during training, clog reward (w_clog 0.2)")
plt.legend(fontsize=7)
plt.savefig("figures/fig_learning_return_clog.png")
print("saved figures/fig_learning_*.png")
