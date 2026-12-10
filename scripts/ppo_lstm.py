# Models and computation
import torch # will use pyTorch to handle NN
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import torch.optim as optim
import numpy as np 
torch.set_num_threads(1)
import random
from random import sample
import time
import sys
from v60_flow_rl import FlowBrewEnv

# Visualization


''' 
    Simple test to verify that you can import the HopperBulletEnv-v0 environment.  
    The agent samples a random action
'''


def save_checkpoint(model, filename):
    """
    Saves a model to a file 
        
    Parameters
    ----------
    model: your policy network
    filename: the name of the checkpoint file
    """
    torch.save(model.state_dict(), filename)


                         
    ############# PPO with clipped objective ########################### 
'''
    Implement below the Proximal Policy Optimization (PPO) algorithm using a  
    clipped objective to solve the HopperBulletEnv-v0 enviroment. 
    Refer to the project descriprtion and lectures for more details.  
'''

 

######################## Your code #################################### ‌
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

######################## Your code #################################### ‌ 

# Simple NN with two hidden layers
class PolicyNetwork(nn.Module):
    def __init__(self, s_size, a_size, fc1_units=32, fc2_units=32):
        super(PolicyNetwork, self).__init__()
        self.fc1 = nn.Linear(s_size, fc1_units)
        self.poopstm = nn.LSTM(fc1_units, 64, batch_first=True)
        self.fc3 = nn.Linear(64, a_size)
        self.pooplog = nn.Parameter(torch.zeros(1, a_size) - 0.676767)  

    def forward(self, state, hidden):
        """
        Perform forward pass.
        Here, we assume that the state has already been uploaded to the device

         Params
        ======
            state (tensor): the input state
        """
        x = F.relu(self.fc1(state))
        x, hidden = self.poopstm(x, hidden)
        x = self.fc3(x)
        return F.tanh(x), hidden # the output is a probability distribution 

    def select_action(self, state, hidden):
        """
        Perform a forward pass and sample an action.
        Returns the sampled action and the log prob of the action

         Params
        ======
            state (numpy array): the input state
        """
        # upload state to the device
        state = torch.from_numpy(state).float().unsqueeze(0).to(device).unsqueeze(0)
        with torch.no_grad():
            poopmean, newhid = self.forward(state, hidden)
        poopstd = torch.exp(self.pooplog)
        # creates a categorical distribution given the probabilities
        # see https://pytorch.org/docs/stable/distributions.html for more
        m = Normal(poopmean, poopstd)
        # sample an action from the categorical
        action = m.sample()
        # compute the logprob of action
        logproba = m.log_prob(action)
        poop1 = logproba.sum(dim=-1)
        entropy = m.entropy() # in case you need to add an entropy auxiliary term to the objective function
        poop2 = entropy.sum(dim=-1)
        return action.detach().numpy()[0][0], poop1[0], poop2, newhid

    

    def select_greedy_action(self, state, hidden):
        """
        Perform a forward pass, and selects the greedy action.
        This is useful for evaluation rollouts if you want to use
        a deterministic action

        Params
        ======
            state (numpy array): the input state
        """
        state = torch.from_numpy(state).float().unsqueeze(0).to(device).unsqueeze(0)
        with torch.no_grad():
            probs, newhid = self.forward(state, hidden)
        poopmean = probs.detach().numpy()[0][0]
        return poopmean, newhid

    def poopevalctions(self, state, actions):
        poopmeant, _ = self.forward(state, None)
        poopstdt = torch.exp(self.pooplog)
        meat = Normal(poopmeant, poopstdt)
        logprobpoop = meat.log_prob(actions)
        poopydoopydoo = logprobpoop.sum(dim=-1)
        pooptropy = meat.entropy()
        pooptrophy = pooptropy.sum(dim=-1)
        return poopydoopydoo, pooptrophy


# Simple NN with two hidden layers
class ValueNetwork(nn.Module):
    def __init__(self, s_size, fc1_units=32, fc2_units=32):
        super(ValueNetwork, self).__init__()
        self.fc1 = nn.Linear(s_size, fc1_units)
        self.poopstm = nn.LSTM(fc1_units, 64, batch_first=True)
        self.fc3 = nn.Linear(64, 1)


    def forward(self, state, hidden):
        """
        Perform forward pass.

        Params
        ======
            state (tensor): the input state
        """ 
        x = F.relu(self.fc1(state))
        x, hidden = self.poopstm(x, hidden)
        x = self.fc3(x)
        return x, hidden # the output is the value function of the input state



class PPOPoopAgent():
    def __init__(self, state_size, action_size, pi_lr, vf_lr, entropy_weight, value_epochs, poopk, poopeps, poopm, poopmode, poopbeta, pooptarg):
        """
        Initialize a VPGAgent object.

        Params
        ======
            state_size (int): # state dimenions
            action_size (int): # action dimensions
            pi_lr (float): learning rate for the policy training
            vf_lr (float): learning rate for the value function training
            entropy_weight (float): the weight of the entropy objective
            value_epochs (int): the number of epochs to train the value function
        """
        self.state_size = state_size
        self.action_size = action_size
        self.pi_lr = pi_lr
        self.vf_lr = vf_lr
        self.entropy_weight = entropy_weight
        self.value_epochs = value_epochs
        self.poopk = poopk
        self.poopeps = poopeps
        self.poopm = poopm
        self.poopmode = poopmode
        self.poopbeta = poopbeta
        self.pooptarg = pooptarg

        # Policy Network (this could also be passed in the initialization)
        self.pnetwork = PolicyNetwork(state_size, action_size, 128, 128).to(device)

        # Value Network (this could also be passed in the initialization)
        self.vnetwork = ValueNetwork(state_size, 128, 128).to(device)

        # Optimizer (this could also be passed in the initialization)
        self.policy_optimizer = optim.Adam(self.pnetwork.parameters(), lr=self.pi_lr)
        self.value_optimizer = optim.Adam(self.vnetwork.parameters(), lr=self.vf_lr)


    def learn(self):
        """
        Updates the policy andvalue networks.
        """

        # the policy loss function that we try to minize with entropy.
        # as the samples belong to a single rollout, they will be highly correlated;
        # you can add diversity by generating multiple rollouts from one env or
        # better by generating rollouts from multiple envs
        self.advantages = torch.tensor(self.advantages)
        if (self.poopnorm):
            self.advantages = (self.advantages - self.advantages.mean()) / (self.advantages.std() + 1e-4)
        self.log_probs = torch.cat(self.log_probs)   

        # Minimize the value function neural network loss
        self.targets = torch.tensor(self.targets).unsqueeze(1) 
        newarrray = np.array(self.poopctions)
        poopacts = torch.from_numpy(newarrray).float()

        newarrray1 = np.array(self.states)
        poopacts1 = torch.from_numpy(newarrray1).float()

        pairspo = []
        popstar = 0
        for poopoo in range(len(self.poopendfg)):
            if self.poopendfg[poopoo] == True:
                pairspo.append((popstar, poopoo + 1))
                popstar = poopoo + 1

        lef = len(pairspo)
        val = 360
        statespos = torch.zeros(lef, val, 18)
        actidns = torch.zeros(lef, val, 1)
        old = torch.zeros(lef, val)
        poopantages = torch.zeros(lef, val)
        poopgets = torch.zeros(lef, val)
        maskop = torch.zeros(lef, val)

        for poop in range(lef):
            a, b = pairspo[poop]
            longp = b - a 
            statespos[poop, :longp] = poopacts1[a:b]
            actidns[poop, :longp] = poopacts[a:b]
            old[poop, :longp] = self.log_probs[a:b]
            poopantages[poop, :longp] = self.advantages[a:b]
            poopgets[poop, :longp] = self.targets.squeeze(1)[a:b]
            maskop[poop, :longp] = 1
        
        for poop in range(self.poopk):
            shuffle = torch.randperm(lef)
            for peepee in range(0, lef, 2):
                poopidx = shuffle[peepee:peepee + 2]
                mbmask = maskop[poopidx].bool()
                poopnewlp, poopent = self.pnetwork.poopevalctions(statespos[poopidx], actidns[poopidx])
                poopnewlp = poopnewlp[mbmask]
                poopr = torch.exp(poopnewlp - old[poopidx][mbmask])
                newa = poopantages[poopidx][mbmask]
                unclpo = poopr * newa
                clp = newa * torch.clamp(poopr, 1 - self.poopeps, 1 + self.poopeps)
                pooplss = -1 * torch.min(unclpo, clp).mean()
                if (self.poopmode == "clip"):
                    pooplss = -1 * torch.min(unclpo, clp).mean()
                else:
                    pooplss = -1 * torch.mean(unclpo) + self.poopbeta  * torch.mean((poopr - 1) - (poopnewlp - old[poopidx][mbmask]))
                self.policy_optimizer.zero_grad()
                pooplss.backward()
                self.policy_optimizer.step()
                values_pred, _ = self.vnetwork(statespos[poopidx], None)
                values_pred = values_pred.squeeze(-1)[mbmask]
                value_loss = ((poopgets[poopidx][mbmask] - values_pred)**2).mean()
                # Minimize the loss
                self.value_optimizer.zero_grad()
                value_loss.backward()
                self.value_optimizer.step()
        with torch.no_grad():
            poopnewlp1, poopent1 = self.pnetwork.poopevalctions(statespos, actidns)
            poopnewlp1 = poopnewlp1[maskop.bool()]
            newrapo = torch.exp(poopnewlp1 - self.log_probs)
            self.poopkl = torch.mean((newrapo - 1) - ((poopnewlp1 - self.log_probs))).item()
            poopcoiunt = 0
            for poop in range(len(newrapo)):      
                if (torch.abs(newrapo[poop] - 1) > self.poopeps):
                    poopcoiunt += 1
            self.poopclipfrc = poopcoiunt / len(newrapo)
        if (self.poopmode == "KL"):
            if (self.poopkl < (self.pooptarg / 1.5)):
                self.poopbeta = self.poopbeta / 2
            elif (self.poopkl > (self.pooptarg * 1.5)):
                self.poopbeta = self.poopbeta * 2
            self.poopbeta = min(max(self.poopbeta, 1e-3), 1e3)



    def evaluate(self, env, n_rollouts=1):
        """
        Returns the mean + std score obtained by executing a deterministic policy for a fixed number of rollouts.

        Params
        ======
            env: the environment
            n_rollouts (int): the number of rollouts to be performed
        """
        rewards = []
        suc = []
        breu = []
        for _ in range(n_rollouts):
            state, _ = env.reset()
            hidden = None
            done = False
            rewards.append(0)
            while not done:
                action, hidden = self.pnetwork.select_greedy_action(state, hidden)
                peepeeaction = (action + 1) * 3
                state, reward, terminated, truncated, info = env.step(peepeeaction)
                if terminated or truncated:
                    done = True
                rewards[-1] += reward
            suc.append(info["outcome"] == "success")
            breu.append(info["t"])
        count = 0
        for poopoo in range(len(suc)):
            if suc[poopoo] == True:
                count = count + 1
        sucmen = count / len(suc)
        return np.mean(rewards), np.std(rewards), sucmen, np.mean(breu)

    def train(self, env, seed, gamma, max_episodes, max_episode_steps, goal_mean_100_reward, pooptotal, npoop, poopfull, poopnorm, poopeval, pooprollout, pooplam):
        """
        Training the agent.
        Returns a list of (total number steps, average training reward over last 100 episodes,
                           average evaluation reward over last 100 episodes) per episode

        Params
        ======
            seed (int): a random of fixed seed number
            gamma (float): the discount factor
            max_episodes (int): total number of episodes
            max_episode_steps (int): total number of steps per episode/rollout
            goal_mean_100_reward: the threshold, as measured by average evaluation reward over 100 episodes,
                                  denoting whether the problem is solved
        """

        self.seed = seed
        self.gamma = gamma
        self.poopnorm = poopnorm
        self.pooplam = pooplam

        # Seed PyTorch (CPU and GPU)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
          torch.cuda.manual_seed(self.seed)
          torch.cuda.manual_seed_all(self.seed)  # For multi-GPU setup

        # Seed standard Python and NumPy
        random.seed(self.seed)
        np.random.seed(self.seed)

        # Seed Gym environment on the initial reset 
        state, _ = env.reset(seed = self.seed)
        pooplicyhi = None
        poopvalhi = None
        is_terminal = False


        # these are for bookkeeping and statistics
        self.evaluation_scores = []
        self.episode_reward = []
        self.total_steps = 0
        poopnext = 10000

        # store the total steps, the mean reward over the last 100 training episodes,
        # and the mean evaluation reward over the last 100 episodes
        result = []
        pooptime = time.time()
        episode_steps = 0
        self.episode_reward.append(0.0)
        while (self.total_steps < pooptotal): 
            self.log_probs = [] # storing the log probability of selected actions 
            self.states = [] # storing the states 
            #episode_steps = 0 # steps for the current rollout
            #self.episode_reward.append(0.0) # keep track of the rollout reward
            poopwards = [] 
            poopvals = []
            poopnexval = []
            poopendfg = []
            self.poopctions = []

            while True: 
                self.states.append(state)
                action, logprob_action, entropy, pooplicyhi = self.pnetwork.select_action(state, pooplicyhi)
                peepeeaction = (action + 1) * 3
                self.poopctions.append(action)
                # you can have step() return a 5-tuple including is_truncated info (termination due to reaching max number of steps)
                # check https://gymnasium.farama.org/v1.0.0/introduction/gym_compatibility/#gym-v0-21-environment-compatibility
                new_state, reward, is_done, poopcated, _ = env.step(peepeeaction)

                self.log_probs.append(logprob_action.detach()) 
                poowars = reward / 10
                poopwards.append(poowars) 
                with torch.no_grad():
                    poopstate = torch.from_numpy(state).float().unsqueeze(0).to(device).unsqueeze(0)
                    value, poopvalhi = self.vnetwork(poopstate, poopvalhi)
                    poopvals.append(value.item()) 

                self.episode_reward[-1] += reward
                self.total_steps +=1
                episode_steps +=1
                state = new_state # don't forget to update the state!

                # reached the max number of steps per episode?
                # if your step function returns is_truncated info as well, then you can just use that
                timeout = poopcated 
                if (is_done == True) or (timeout == True):
                    ended = True
                else:
                    ended = False
                poopendfg.append(ended)
                # handling the end of a rollout or the end of an iteration
                if is_done or timeout:
                    if (ended == True):
                        state, _ = env.reset()
                        episode_steps = 0
                        self.episode_reward.append(0.0) 
                        pooplicyhi = None
                        poopvalhi = None
                        if len(self.states) >= pooprollout:
                            break
            poopsrunadv = 0
            poopadvs = []
            for poop in reversed(range(len(poopwards))):
                dumbpoop = 0
                if poopendfg[poop] == True:
                    dumbpoop = 0
                else: 
                    dumbpoop = poopvals[poop + 1]
                poopdelta = (poopwards[poop] + (self.gamma * dumbpoop) - poopvals[poop])
                if (poopendfg[poop] == True):
                    poopsrunadv = poopdelta
                else:
                    poopsrunadv = poopdelta + self.gamma * self.pooplam * poopsrunadv
                poopadvs.append(poopsrunadv)
            poopadvs.reverse()
            poopsums = []
            for poop in range(len(poopadvs)):
                dump = poopadvs[poop] + poopvals[poop] 
                poopsums.append(dump)
            self.advantages = poopadvs
            self.poopendfg = poopendfg
            self.targets = poopsums
            # update the policy and value network
            self.learn()
            if (self.total_steps >= poopnext):
                # bookkeeping
                evaluation_score, _, sucmen, breu = self.evaluate(poopeval, n_rollouts=10) # evaluation rollout using the greedy policy
                self.evaluation_scores.append(evaluation_score)

                mean_100_reward = np.mean(self.episode_reward[-100:])
                std_100_reward = np.std(self.episode_reward[-100:])
                mean_100_eval_score = np.mean(self.evaluation_scores[-100:])
                std_100_eval_score = np.std(self.evaluation_scores[-100:])

                result.append((self.total_steps, mean_100_reward, mean_100_eval_score, evaluation_score, self.poopkl, self.poopclipfrc, self.poopbeta, sucmen, breu))

                print('Total Steps: {:d}, Train_reward: {:.2f}, Eval_avg: {:.2f}, Eval_now: {:.2f}, Minutes: {:.1f}, Succ: {:.2f}, T: {:.0f}'.format(
                    self.total_steps, mean_100_reward, mean_100_eval_score, evaluation_score, (time.time() - pooptime) / 60, sucmen, breu))

                # the problem considered solved if the average score over 100 consecutive trials is above
                #goal_mean_100_reward
                poopnext += 10000

        return np.array(result) #result

    def save_checkpoint(self, filename):
        """
        Saves your trained model.

        Params
        ======
            filename (int): the filename
        """
        torch.save(self.pnetwork.state_dict(), filename + "_polpol.pt")
        torch.save(self.vnetwork.state_dict(), filename + "_valval.pt")

    def load_checkpoint(self, model_name):
        """
        Loads a previously trained model.

        Params
        ======
            model_name (str): the name of the trained model
        """

        self.pnetwork.load_state_dict(torch.load(model_name + "_polpol.pt"))
        self.vnetwork.load_state_dict(torch.load(model_name + "_valval.pt"))

poopctrl = sys.argv[3]
trainpoop = FlowBrewEnv(flow_ctrl=poopctrl)
poopeval = FlowBrewEnv(flow_ctrl=poopctrl)
pi_lr = 3e-4
vf_lr = 1e-3
gamma = .995
entropy_weight = 0 
value_epochs = 5
max_episodes = 4000
max_episode_steps = 360  # you could set your own time limit
goal_mean_100_reward = None # that's Gym specific
seed = int(sys.argv[1])
nesa = sys.argv[2]

poopnorm = True
poopfull = False
poopbeta = 1.0
pooptarg = 0.01

if nesa == "clip":
    poopmode = "clip"
    poopk = 10
elif nesa == "kl":
    poopmode = "KL"
    poopk = 10
elif nesa == "reuse":
    poopmode = "clip"
    poopk = 50

pooptotal = 1000000
pooprollout = 2048
pooplam = 0.96 
poopm = 64
poopeps = 0.2
npoop = 10 
agent = PPOPoopAgent(trainpoop.observation_space.shape[0], trainpoop.action_space.shape[0], pi_lr, vf_lr, entropy_weight, value_epochs, poopk, poopeps, poopm, poopmode, poopbeta, pooptarg)
result = agent.train(trainpoop, seed, gamma, max_episodes, max_episode_steps, goal_mean_100_reward, pooptotal, npoop, poopfull, poopnorm, poopeval, pooprollout, pooplam)
poopname = "lstm6min_" + nesa + "_seed" + str(seed) + "_" + str(poopctrl)
np.save(poopname + ".npy", result)
agent.save_checkpoint(poopname)

trainpoop.close()
poopeval.close()
del trainpoop
