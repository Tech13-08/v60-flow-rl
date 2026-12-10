import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

poopdata = np.load("probe_data.npz")
H = poopdata["H"]
C = poopdata["C"]
O = poopdata["O"]
R = poopdata["R"]
G = poopdata["G"]
E = poopdata["E"]

epotrue = []
epofalse = []
for poopoo in range(len(E)):
    if E[poopoo] < 70:
        epotrue.append(True)
        epofalse.append(False)
    else:
        epofalse.append(True)
        epotrue.append(False)
epotrue = np.array(epotrue)
epofalse = np.array(epofalse)

gluon = np.concatenate((H, C), axis=1)
glutw = np.concatenate((H, C, O), axis=1)


def func(X, Y):
    ones = np.ones((X.shape[0], 1))
    newx = np.concatenate((X, ones), axis=1)
    poopweights = np.linalg.solve((newx[epotrue].T @ newx[epotrue]), (newx[epotrue].T @ Y[epotrue]))
    pred = newx[epofalse] @ poopweights
    pooptest = Y[epofalse]
    poopmean = np.mean(pooptest)
    ssres = 0
    sstoal = 0
    for poop in range(len(pooptest)):
        ssres += (pooptest[poop] - pred[poop]) ** 2
        sstoal += (pooptest[poop] - poopmean) ** 2
    return round(float(1 - ssres / sstoal), 3)


poopclog = [func(O, R), func(gluon, R), func(glutw, R)]
poopgrind = [func(O, G), func(gluon, G), func(glutw, G)]
print("clog sensors, lstm memory, memory and sensors", poopclog)
print("grind sensors, lstm memory, memory and sensors", poopgrind)

os.makedirs("figures", exist_ok=True)
poopx = np.arange(3)
plt.figure()
plt.bar(poopx - 0.18, poopclog, 0.36, color="tab:red", label="hidden clog level (R/R0)")
plt.bar(poopx + 0.18, poopgrind, 0.36, color="tab:brown", label="hidden grind size")
for poop in range(3):
    plt.text(poopx[poop] - 0.18, poopclog[poop] + 0.01, str(round(poopclog[poop], 2)), ha="center", fontsize=8)
    plt.text(poopx[poop] + 0.18, poopgrind[poop] + 0.01, str(round(poopgrind[poop], 2)), ha="center", fontsize=8)
plt.xticks(poopx, ["sensors only", "LSTM memory", "memory + sensors"])
plt.ylim(0, 0.75)
plt.ylabel("R^2 on 30 held out episodes")
plt.title("Memory probe: linear readout of hidden coffee state")
plt.legend()
plt.savefig("figures/fig_probe.png")
print("saved figures/fig_probe.png")
