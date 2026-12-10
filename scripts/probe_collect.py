import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from v60_flow_rl import FlowBrewEnv


class PolicyNetwork(nn.Module):
    def __init__(self, s_size, a_size, fc1_units=128):
        super(PolicyNetwork, self).__init__()
        self.fc1 = nn.Linear(s_size, fc1_units)
        self.poopstm = nn.LSTM(fc1_units, 64, batch_first=True)
        self.fc3 = nn.Linear(64, a_size)
        self.pooplog = nn.Parameter(torch.zeros(1, a_size))

    def forward(self, state, hidden):
        x = F.relu(self.fc1(state))
        x, hidden = self.poopstm(x, hidden)
        x = self.fc3(x)
        return F.tanh(x), hidden


poopname = sys.argv[1]
poopisodes = 100
if len(sys.argv) > 2:
    poopisodes = int(sys.argv[2])
poopctrl = "full"
if poopname.endswith("_none"):
    poopctrl = "none"

poopbrain = PolicyNetwork(18, 1)
poopbrain.load_state_dict(torch.load(poopname + "_polpol.pt", map_location="cpu", weights_only=True))
poopbrain.eval()
poopenv = FlowBrewEnv(flow_ctrl=poopctrl)

poophids = []
poopcells = []
poopobs = []
poopclog = []
poopgrind = []
pooppump = []
poopepnum = []
pooptime = []

for poop in range(poopisodes):
    state, info = poopenv.reset(seed=10000 + poop)
    poophidden = None
    done = False
    while not done:
        with torch.no_grad():
            poopstate = torch.from_numpy(state).float().unsqueeze(0).unsqueeze(0)
            poopmean, poophidden = poopbrain(poopstate, poophidden)
        poophids.append(poophidden[0].view(-1).numpy().copy())
        poopcells.append(poophidden[1].view(-1).numpy().copy())
        poopobs.append(state.copy())
        poopclog.append(info["R_ratio"])
        poopgrind.append(info["grind_um"])
        pooppump.append(info["pump_gain"])
        poopepnum.append(poop)
        pooptime.append(info["t"])
        peepeeaction = (poopmean.view(-1).numpy() + 1) * 3
        state, reward, terminated, truncated, info = poopenv.step(peepeeaction)
        if terminated or truncated:
            done = True

np.savez("probe_data.npz", H=np.array(poophids), C=np.array(poopcells), O=np.array(poopobs),
         R=np.array(poopclog), G=np.array(poopgrind), P=np.array(pooppump),
         E=np.array(poopepnum), T=np.array(pooptime))
print("saved probe_data.npz:", len(poophids), "steps from", poopisodes, "episodes", poopname, poopctrl)