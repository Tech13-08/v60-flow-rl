import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from v60_flow_rl import FlowBrewEnv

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

gluon = np.concatenate((H, C), axis = 1)
glutw = np.concatenate((H, C, O), axis = 1)

def func(X, Y):
    ones = np.ones((X.shape[0], 1))
    newx = np.concatenate((X, ones), axis = 1)
    pow = np.linalg.solve((newx[epotrue].T @ newx[epotrue]), (newx[epotrue].T @ Y[epotrue]))
    pred = newx[epofalse] @ pow

    pooptest = Y[epofalse]
    poopmean = np.mean(pooptest)
    ssres = 0
    sstoal = 0
    for poop in range(len(pooptest)):
        ssres += (pooptest[poop] - pred[poop])**2
        sstoal += (pooptest[poop] - poopmean)**2

    return 1 - ssres / sstoal

print("clog sensors ", func(O, R))
print("clog lstlm ", func(gluon, R))
print("clog memory and sensors ", func(glutw, R))
print("grind sensors ", func(O, G))
print("grind lstml ", func(gluon, G))
print("grind memory and senseors ", func(glutw, G))