
import random
import numpy as np

import gym
import random
import math
import torch
import torch.nn as nn
import torch.optim as optim
from torch.autograd import Variable
import torch.nn.functional as F
import matplotlib.pyplot as plt

import argparse
import os
import copy
import sys
import pickle
EPS_START = 0.9  # e-greedy threshold start value
EPS_END = 0.05  # e-greedy threshold end value
EPS_DECAY = 200  # e-greedy threshold decay
GAMMA = 0.8  # Q-learning discount factor
LR = 0.001  # NN optimizer learning rate
HIDDEN_LAYER = 128  # NN hidden layer size
BATCH_SIZE = 32  # Q-learning batch size

class vNetwork(nn.Module):
    def __init__(self):
        nn.Module.__init__(self)
        self.l1 = nn.Linear(8, HIDDEN_LAYER)
        self.l2 = nn.Linear(HIDDEN_LAYER, 4)
        # self.l3 = nn.Linear(128, 4)
        # self.l1 = nn.Linear(20, HID
        # self.l2 = nn.Linear(HIDDEN_

    def forward(self, x):
        x = F.sigmoid(self.l1(x))
        x = self.l2(x)
        x = F.softmax(x)
        # x = self.l3(x)
        return x

class cNetwork(nn.Module):
    def __init__(self):
        nn.Module.__init__(self)
        self.l1 = nn.Linear(8, HIDDEN_LAYER)
        self.l2 = nn.Linear(HIDDEN_LAYER, 4)
        # self.l3 = nn.Linear(128, 4)
        # self.l1 = nn.Linear(20, HID
        # self.l2 = nn.Linear(HIDDEN_

    def forward(self, x):
        x = F.sigmoid(self.l1(x))
        x = self.l2(x)
        x = F.softmax(x)
        # x = self.l3(x)
        return x


class MAXQAgentNN:
    def __init__(self, states, env, maxAction, state_space, action_space):
        self.state = states
        self.action = {}
        for ts in env.ts_ids:
            self.action[ts] = random.randint(0,maxAction)
        self.alpha = 0.5
        self.gamma = 0.95
        self.rsum = 0
        self.done = False
        not_pr_acts = 3
        self.state_space = state_space
        self.action_space = action_space.n + not_pr_acts
        self.savedFile = None
        self.next_action_time = {}
        self.phase = {}
        self.phaseIndex = {}
        self.lastReward = 0
        self.V = vNetwork()
        self.Vopt = optim.Adam(self.V.parameters(), LR)
        self.C = cNetwork()
        self.Copt = optim.Adam(self.C.parameters(), LR)
        self.V_copy = copy(self.Vopt)
        self.nonEncodeState = {}
        nsStraight = self.nsStraight = 0
        nsTurn = self.nsTurn = 1
        ewStraight = self.ewStraight = 2
        ewTurn = self.ewTurn = 3
        ns = self.northsouth = 4
        ew = self.eastwest = 5
        self.root = 6

        self.graph = [
            set(),  # nsStraight
            set(),  # nsTurn
            set(),  # ewStraight
            set(),  # ewTurn
            [nsStraight, nsTurn],  # north/south -> nsStraight, nsTurn
            [ewStraight, ewTurn],  # east/west -> ewStraight, ewTurn
            [ns, ew],  # root -> ns, ew
        ]

    def learnV(self, next_state, reward, ts, env):
        if next_state not in self.V:
            self.V[next_state] = [-100 for _ in range(self.action_space +1)]

        s = self.state[ts]

        if s not in self.V:
            self.V[s] = [-100 for _ in range(self.action_space+1)]

        a = self.action[ts]

        if self.V[s][a] == -100:
            self.V[s][a] = 0

        self.V[s][a] = (1 - self.alpha) * self.V[s][a] + self.alpha * reward

    def greedAct(self, act, s, env):
        e = 0.001
        Q = np.arange(0)
        possible_a = np.arange(0)
        for act2 in self.graph[act]:
            if self.is_primitive(act2) or (not self.is_terminal(act2, self.done)):
                for i in env.ts_ids:
                    if s[i] in self.V and s[i] in self.C[act2]:
                        Q = np.concatenate((Q, [self.V[s[i]][act2] + self.C[act2][s[i]][act]]))
                    possible_a = np.concatenate((possible_a, [act2]))


        if np.random.rand(1) < e or len(Q) == 0:
            return np.random.choice(possible_a)
        else:
            max_arg = np.argmax(Q)
            return possible_a[max_arg]

    def evaluate(self, act, s):
        if self.is_primitive(act):
            return self.V_copy[s][act]
        else:
            for j in self.graph[act]:
                self.V_copy[s][j] = self.evaluate(j, s)
            Q = np.arange(0)
            for a2 in self.graph[act]:
                Q = np.concatenate((Q, [self.V_copy[s][a2]]))
            max_arg = np.argmax(Q)
            return self.V_copy[s][max_arg]

    def is_primitive(self, act):
        if act < 4:
            return True
        else:
            return False

    def is_terminal(self, a, done):
        if done:
            return True
        elif a == self.root:
            return done
        elif self.is_primitive(a):
            # just else
            return True