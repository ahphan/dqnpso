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
import sys
import pickle
from datetime import datetime

# hyper parameters
EPS_START = 0.9  # e-greedy threshold start value
EPS_END = 0.05  # e-greedy threshold end value
EPS_DECAY = 200  # e-greedy threshold decay
GAMMA = 0.8  # Q-learning discount factor
LR = 0.001  # NN optimizer learning rate
HIDDEN_LAYER = 128  # NN hidden layer size for SINGLE
#HIDDEN_LAYER = 256
BATCH_SIZE = 32  # Q-learning batch size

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
                     default=r'C:\Users\ashle\PycharmProjects\dqnpso\nets\triple-intersection\2interconv.rou.xml',
                     help="Route definition xml file.\n")
    prs.add_argument("-net", dest="net", type=str,
                     default=r'C:\Users\ashle\PycharmProjects\dqnpso\nets\triple-intersection\2intersection.net.xml',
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
    prs.add_argument("-s", dest="seconds", type=int, default=1800, required=False, help="Number of simulation seconds.\n")
    prs.add_argument("-r", dest="reward", type=str, default='wait', required=False, help="Reward function: [-r queue] for average queue reward or [-r wait] for waiting time reward.\n")
    prs.add_argument("-runs", dest="runs", type=int, default=100, help="Number of runs.\n")
    args = prs.parse_args()
    experiment_time = datetime.now().strftime("%m%d%Y-%H%M%S")
    if (args.fixed):
        out_csv = '/Users/ashleyphan/PycharmProjects/psosumo/experiments/outputs/2way-single-intersection/fixedtest_' + experiment_time
    else:
        out_csv = r'C:\Users\ashle\PycharmProjects\dqnpso\experiments\outputs\3-intersection\qlearning\100-2-inter-deepqlearningtest_' + experiment_time

    env = SumoEnvironment(net_file=args.net,
                          route_file=args.route,
                          out_csv_name=out_csv,
                          use_gui=args.gui,
                          num_seconds=args.seconds,
                          min_green=args.min_green,
                          max_green=args.max_green,
                          fixed_ts=args.fixed,
                          sumo_warnings=False)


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

    model = Network()
    optimizer = optim.Adam(model.parameters(), LR)
    steps_done = 0
    initial_states = env.reset()


    def select_action(state):
        global steps_done
        sample = random.random()
        eps_threshold = EPS_END + (EPS_START - EPS_END) * math.exp(-1. * steps_done / EPS_DECAY)
        steps_done += 1
        if sample > eps_threshold:
            # return argmaxQ
            return model(Variable(state, volatile=True).type(torch.FloatTensor)).data.max(1)[1].view(1, 1)
        else:
            # return random action
            #return torch.LongTensor([[random.randrange(2)]])
            return random.randint(0,3)

    def select_best(state):
        return model(Variable(state, volatile=True).type(torch.FloatTensor)).data.max(1)[1].view(1, 1)

    # %% MEMORY REPLAY
    class ReplayMemory:
        def __init__(self, capacity):
            self.capacity = capacity
            self.memory = []

        def push(self, transition):
            self.memory.append(transition)
            if len(self.memory) > self.capacity:
                del self.memory[0]

        def sample(self, batch_size):
            return random.sample(self.memory, batch_size)

        def __len__(self):
            return len(self.memory)


    # %%
    memory = ReplayMemory(10000)
    episode_durations = []
    totalReward = []

    def run_episode(e, environment,initialState):
        #state = env.encode(initialState['t'],'t')
        #state = {ts: env.encode(initialState[str(ts)],str(ts)) for ts in env.traffic_signals.keys()}
        state = {ts: initialState[str(ts)] for ts in env.traffic_signals.keys()}

        done = {'__all__': False}
        infos = []
        last_reward = 0
        steps = 0

        while not done['__all__']:
            #environment.render()
            action = {}
            for ts in env.traffic_signals.keys():
                action[str(ts)] = select_action(torch.FloatTensor([state[str(ts)]]))
                environment.traffic_signals[ts].time_since_last_phase_change = 20
            next_state, reward, done, _ = environment.step(action, last_reward)

            # negative reward when attempt ends
            # if done:
            #     reward = -10
            for ts in env.traffic_signals.keys():
                memory.push((torch.FloatTensor([state[str(ts)]]),
                            torch.LongTensor([[action[str(ts)]]]),  # action is already a tensor
                             torch.FloatTensor([next_state[str(ts)]]),
                            #torch.FloatTensor([env.encode(next_state[str(ts)],str(ts))]),
                            torch.FloatTensor([reward[str(ts)]])))

            learn()

            #state = env.encode(next_state['t'],'t')
            #state = {ts: env.encode(next_state[str(ts)],str(ts)) for ts in env.traffic_signals.keys()}
            state = {ts: next_state[str(ts)] for ts in env.traffic_signals.keys()}

            steps += 1
            #last_reward = reward['t']
            for ts in env.traffic_signals.keys():
                last_reward += reward[str(ts)]
            totalReward.append(last_reward)
            if done['__all__']:
                # print("{2} Episode {0} finished after {1} steps".format(e, steps, '\033[92m' if steps >= 195 else '\033[99m'))
                print("Episode {0} finished after {1} steps".format(e, steps))
                episode_durations.append(steps)
                break

    totalLoss = []
    # %% TRAIN THE MODEL
    def learn():
        if len(memory) < BATCH_SIZE:
            return

        # random transition batch is taken from experience replay memory
        transitions = memory.sample(BATCH_SIZE)
        batch_state, batch_action, batch_next_state, batch_reward = zip(*transitions)

        batch_state = Variable(torch.cat(batch_state))
        batch_action = Variable(torch.cat(batch_action))
        batch_reward = Variable(torch.cat(batch_reward))
        batch_next_state = Variable(torch.cat(batch_next_state))

        # current Q values are estimated by NN for all actions
        current_q_values = model(batch_state).gather(1, batch_action)
        # expected Q values are estimated from actions which gives maximum Q value
        max_next_q_values = model(batch_next_state).detach().max(1)[0]
        expected_q_values = batch_reward + (GAMMA * max_next_q_values)

        # loss is measured from error between current and newly expected Q values
        loss = F.smooth_l1_loss(current_q_values.reshape_as(expected_q_values), expected_q_values)
        totalLoss.append(loss.item())
        # backpropagation of loss to NN
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


    EPISODES = args.runs  # number of episodes
    # establish the environment
    #env = gym.make('CartPole-v0')

    for e in range(EPISODES):
        run_episode(e, env, initial_states)
        initial_states = env.reset()

    print('Complete')
    plt.plot(totalLoss)
    plt.show()

    output = r"C:\Users\ashle\PycharmProjects\dqnpso\trainedAgents\3-intersection\qlearning\deepqlearning" + str(
        args.seconds) + 'steps_' + experiment_time + '.pt'
    #open(output, "x")
    with open(output, 'wb') as f:
        torch.save(model, f)
    env.close()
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
    #ql_agents['t'].state = initial_states
    last_reward = 0
    #s = {ts: testEnv.encode(state[str(ts)], str(ts)) for ts in env.traffic_signals.keys()}
    s = {ts: state[str(ts)] for ts in testEnv.ts_ids}
    model.eval()
    while not done["__all__"]:
        #action = {'t': select_best(torch.FloatTensor([s]))}
        action = {}
        for ts in testEnv.ts_ids:
            with torch.no_grad():
                a = model(torch.FloatTensor(s[str(ts)]))
                a = torch.argmax(a)
                num = a.item()
                action[ts] = num
            testEnv.traffic_signals[ts].time_since_last_phase_change = 20
        #action = {ts: select_best(torch.FloatTensor([s[str(ts)]])) for ts in env.traffic_signals.keys()}
        state, r, done, _ = testEnv.step(action=action, lastReward=last_reward)
        s = {}
        for ts in testEnv.ts_ids:
            last_reward += r[str(ts)]
            #s[str(ts)] = testEnv.encode(state[str(ts)],str(ts))
            s[str(ts)] = state[str(ts)]

    testEnv.save_csv(out_csv, 1)
    testEnv.close()
