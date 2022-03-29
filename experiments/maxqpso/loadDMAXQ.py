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
from datetime import datetime
from sumo_rl.agents.maxq_agent import MAXQAgent

# hyper parameters
EPS_START = 0.9  # e-greedy threshold start value
EPS_END = 0.05  # e-greedy threshold end value
EPS_DECAY = 200  # e-greedy threshold decay
GAMMA = 0.8  # Q-learning discount factor
LR = 0.001  # NN optimizer learning rate
HIDDEN_LAYER = 128  # NN hidden layer size
BATCH_SIZE = 64  # Q-learning batch size

if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
else:
    sys.exit("Please declare the environment variable 'SUMO_HOME'")

import traci
from sumo_rl import SumoEnvironment
from sumo_rl.agents import QLAgent
from sumo_rl.exploration import EpsilonGreedy

if __name__ == '__main__':

    prs = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter,
                                  description="""Q-Learning Single-Intersection""")
    prs.add_argument("-route", dest="route", type=str,
                     default=r'C:\Users\ashle\PycharmProjects\dqnpso\nets\triple-intersection\50003inter.rou.xml',
                     help="Route definition xml file.\n")
    prs.add_argument("-net", dest="net", type=str,
                     default=r'C:\Users\ashle\PycharmProjects\dqnpso\nets\triple-intersection\3intersection.net.xml',
                     help="Net definition xml file.\n")
    prs.add_argument("-a", dest="alpha", type=float, default=0.1, required=False, help="Alpha learning rate.\n")
    prs.add_argument("-g", dest="gamma", type=float, default=0.99, required=False, help="Gamma discount rate.\n")
    prs.add_argument("-e", dest="epsilon", type=float, default=0.05, required=False, help="Epsilon.\n")
    prs.add_argument("-me", dest="min_epsilon", type=float, default=0.005, required=False, help="Minimum epsilon.\n")
    prs.add_argument("-d", dest="decay", type=float, default=1.0, required=False, help="Epsilon decay.\n")
    prs.add_argument("-mingreen", dest="min_green", type=int, default=5, required=False, help="Minimum green time.\n")
    prs.add_argument("-maxgreen", dest="max_green", type=int, default=30, required=False, help="Maximum green time.\n")
    prs.add_argument("-gui", action="store_true", default=True, help="Run with visualization on SUMO.\n")
    prs.add_argument("-fixed", action="store_true", default=False, help="Run with fixed timing traffic signals.\n")
    prs.add_argument("-s", dest="seconds", type=int, default=1000, required=False,
                     help="Number of simulation seconds.\n")
    prs.add_argument("-r", dest="reward", type=str, default='wait', required=False,
                     help="Reward function: [-r queue] for average queue reward or [-r wait] for waiting time reward.\n")
    prs.add_argument("-runs", dest="runs", type=int, default=1, help="Number of runs.\n")
    args = prs.parse_args()
    experiment_time = datetime.now().strftime("%m%d%Y-%H%M%S")
    if (args.fixed):
        out_csv = '/Users/ashleyphan/PycharmProjects/psosumo/experiments/outputs/2way-single-intersection/fixedtest_' + experiment_time
    else:
        out_csv = r'C:\Users\ashle\PycharmProjects\dqnpso\experiments\outputs\3-intersection\maxqpso\reload-deepmaxqtest_' + experiment_time


    # %% DQN NETWORK ARCHITECTURE


class Network(nn.Module):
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


def select_best(state):
    return model(Variable(state, volatile=True).type(torch.FloatTensor)).data.max(1)[1].view(1,
                                                                                             1)  # %% TRAIN THE MODEL


PATH = r'C:\Users\ashle\PycharmProjects\dqnpso\trainedAgents\3-intersection\maxqpso\dmaxqlearning3000steps_03202022-222103.pt'
model = torch.load(PATH)
model.eval()


testEnv = SumoEnvironment(
    net_file=args.net,
    route_file=args.route,
    out_csv_name=out_csv,
    use_gui=args.gui,
    num_seconds=1000,
    min_green=args.min_green,
    max_green=args.max_green,
    fixed_ts=args.fixed,
    sumo_warnings=False)

done = {'__all__': False}
state = testEnv.reset()
# ql_agents['t'].state = initial_states
last_reward = 0
# s = {ts: testEnv.encode(state[str(ts)], str(ts)) for ts in env.traffic_signals.keys()}
s = {ts: state[str(ts)] for ts in testEnv.ts_ids}
i = -1
while not done["__all__"]:
    # action = {'t': select_best(torch.FloatTensor([s]))}
    action = {}
    for ts in testEnv.ts_ids:
        with torch.no_grad():
            a = model(torch.FloatTensor(s[str(ts)]))
            a = torch.argmax(a)
            num = a.item()
            action[ts] = num
        #action[ts] = i + 1
        # action[str(ts)] = select_action(torch.FloatTensor([s[str(ts)]]), s, testEnv, ts)
        testEnv.traffic_signals[ts].time_since_last_phase_change = 20
        # action = {ts: select_best(torch.FloatTensor([s[str(ts)]])) for ts in env.traffic_signals.keys()}
    i += 1
    state, r, done, _ = testEnv.step(action=action, lastReward=last_reward)
    s = {}
    for ts in testEnv.ts_ids:
        last_reward += r[str(ts)]
        # s[str(ts)] = testEnv.encode(state[str(ts)],str(ts))
        s[str(ts)] = copy.deepcopy(state[str(ts)])

testEnv.save_csv(out_csv, 1)
testEnv.close()