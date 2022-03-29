import gym
import random
import numpy as np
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
from sumo_rl.agents.maxq_agent import Swarm
from sumo_rl.agents.maxq_agent import Particle

# hyper parameters
EPS_START = 0.9  # e-greedy threshold start value
EPS_END = 0.05  # e-greedy threshold end value
EPS_DECAY = 200  # e-greedy threshold decay
GAMMA = 0.8  # Q-learning discount factor
LR = 0.001  # NN optimizer learning rate
HIDDEN_LAYER = 264  # NN hidden layer size
BATCH_SIZE = 32  # Q-learning batch size
MAXQSTEPS = 40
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
    prs.add_argument("-s", dest="seconds", type=int, default=1800, required=False,
                     help="Number of simulation seconds.\n")
    prs.add_argument("-r", dest="reward", type=str, default='wait', required=False,
                     help="Reward function: [-r queue] for average queue reward or [-r wait] for waiting time reward.\n")
    prs.add_argument("-runs", dest="runs", type=int, default=5, help="Number of runs.\n")
    args = prs.parse_args()
    experiment_time = datetime.now().strftime("%m%d%Y-%H%M%S")
    if (args.fixed):
        out_csv = '/Users/ashleyphan/PycharmProjects/psosumo/experiments/outputs/2way-single-intersection/fixedtest_' + experiment_time
    else:
        out_csv = r'C:\Users\ashle\PycharmProjects\dqnpso\experiments\outputs\3-intersection\maxqpso\5eps-1000.0-2-inter-MAXQPSO_' + experiment_time

    env = SumoEnvironment(net_file=args.net,
                          route_file=args.route,
                          out_csv_name=out_csv,
                          use_gui=args.gui,
                          num_seconds=args.seconds,
                          min_green=args.min_green,
                          max_green=args.max_green,
                          fixed_ts=args.fixed,
                          sumo_warnings=False)

    # singleEnv = SumoEnvironment(
    #     net_file=r'C:\Users\ashle\PycharmProjects\dqnpso\nets\triple-intersection\single3inter.net.xml',
    #     route_file=r'C:\Users\ashle\PycharmProjects\dqnpso\nets\triple-intersection\single3interconv.rou.xml',
    #     out_csv_name=out_csv,
    #     use_gui=args.gui,
    #     num_seconds=args.seconds,
    #     min_green=args.min_green,
    #     max_green=args.max_green,
    #     fixed_ts=args.fixed,
    #     sumo_warnings=False)


    # %% DQN NETWORK ARCHITECTURE
    #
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
    startStates = {}
    for ts in env.ts_ids:
        startStates[ts] = env.encode(initial_states[ts], ts)
    mAgent = MAXQAgent(startStates, env, maxAction=3, state_space=env.observation_space, action_space=env.action_space)
    phases = {}
    for ts in env.ts_ids:
        phases[ts] = []
        mAgent.V = {mAgent.state[ts]: [0 for _ in range(mAgent.action_space + 1)]}
        mAgent.C = [{mAgent.state[ts]: [0 for _ in range(mAgent.action_space + 1)]} for _ in range(mAgent.action_space)]

        env.traffic_signals[ts].time_since_last_phase_change = 20
        for i in range(len(env.traffic_signals[ts].all_phases)):
            phases[ts].append(env.traffic_signals[ts].all_phases[i].state)

    s, r, done, _ = env.step(action=mAgent.action, lastReward=0)
    path = r'C:\Users\ashle\PycharmProjects\dqnpso\experiments\maxqpso\p'
    mAgent.savedFile = env.save(path, -1)
    mainFile = env.save(path, 0)
    mainStates = {}
    for ts in env.ts_ids:
        mainStates[ts] = {"state": s[ts], "phase": copy.deepcopy(env.getRYGState(ts)),
                          "next_action_time": copy.deepcopy(env.traffic_signals[ts].next_action_time),
                          "green_phase": copy.deepcopy(env.traffic_signals[ts].green_phase),
                          "phase_index": copy.deepcopy(phases[ts][env.traffic_signals[ts].green_phase])}

    for ts in env.ts_ids:
        encEnv = env.encode(s[ts], ts)
        mAgent.rsum += r[ts]
        mAgent.lastReward = r[ts]
        mAgent.learnV(encEnv, r[ts], ts, env)
        mAgent.next_action_time[ts] = copy.deepcopy(env.traffic_signals[ts].next_action_time)
        mAgent.phase[ts] = copy.deepcopy(phases[ts][env.traffic_signals[ts].green_phase])
        mAgent.phaseIndex = copy.deepcopy(env.traffic_signals[ts].green_phase)
    for ts in env.ts_ids:
        mAgent.nonEncodeState[ts] = s[ts]
        mAgent.state[ts] = env.encode(s[ts], ts)
    mAgent.V_copy = mAgent.V.copy()

    mainSwarm = Swarm(len(env.ts_ids), mAgent.state, mAgent.graph[6], env, env.ts_ids)
    mainSwarm.gbestPos = mainSwarm.population[random.randint(0,len(mainSwarm.population)-1)].pos
    # for particle in mainSwarm.population:
    #     particle.localPop = Swarm(4, s, mAgent.graph[particle.pos], env, [env.ts_ids[tsIndex]])
    #     tsIndex += 1

    def MAXQ(i, s, localSwarm):
        count = 0
        if mAgent.done:
            i = 7

        if mAgent.is_primitive(i):
            for step in range(15):
                next_state, r, done, _ = env.step(mAgent.action, lastReward=mAgent.lastReward)

                mAgent.lastReward = 0
                for ts in env.ts_ids:
                #     memory.push((torch.FloatTensor([mAgent.nonEncodeState[ts]]),
                #                  torch.LongTensor([[mAgent.action[ts]]]),
                #                  torch.FloatTensor([next_state[ts]]),
                #                  torch.FloatTensor([r[ts]])))
                    encEnv = env.encode(next_state[ts], ts)
                #     mAgent.rsum += r[ts]
                #     mAgent.lastReward += r[ts]
                    mAgent.learnV(encEnv, r[ts], ts, env)
                #     mAgent.next_action_time[ts] = copy.deepcopy(env.traffic_signals[ts].next_action_time)
                #     mAgent.phase[ts] = copy.deepcopy(phases[ts][env.traffic_signals[ts].green_phase])
                #     mAgent.phaseIndex = copy.deepcopy(env.traffic_signals[ts].green_phase)
                mAgent.V_copy = mAgent.V.copy()

            return [1, r, next_state, done['__all__']]
        elif i <= mAgent.root:
            count = 0
            while not mAgent.is_terminal(i, mAgent.done) and count < MAXQSTEPS:

                # if (i == 4 or i == 5):
                if (i == 4 or i == 5):
                    mAgentOld = copy.deepcopy(mAgent.action)
                    for lp in range(len(localSwarm)):
                        env.start(mAgent.savedFile)
                        for particle in localSwarm:
                            env.traffic_signals[particle.ts_id].time_since_last_phase_change = 20
                            env.traffic_signals[particle.ts_id].next_action_time = mAgent.next_action_time[particle.ts_id]
                            mAgent.action[particle.ts_id] = particle.localPop.population[lp].pos
                        a = 0
                        [N, r, s, savedFile] = MAXQ(a, s, localSwarm)
                        for ts in env.ts_ids:
                            if r[ts] > localSwarm[int(ts)].localPop.gbestReward:
                                localSwarm[int(ts)].localPop.setBest(mAgent.action[ts], r[ts])
                    # for locPart in localSwarm.population:
                    #     env.start(mAgent.savedFile)
                    #     env.traffic_signals[locPart.ts_id].time_since_last_phase_change = 20
                    #     env.traffic_signals[locPart.ts_id].next_action_time = mAgent.next_action_time[locPart.ts_id]
                    #
                    #     mAgent.action[locPart.ts_id] = locPart.pos

                    #a = 0
                    return [N, r, s, mAgent.savedFile]
                        #for particle in mainSwarm.population:

                    # for ts in env.ts_ids:
                    #     env.traffic_signals[ts].time_since_last_phase_change = 20
                    #     mAgent.action[ts] = mAgent.greedAct(i,s, env)
                    # a = 0
                else:
                    # a = mAgent.greedAct(i, s, env)
                    tsIndex = 0
                    for particle in mainSwarm.population:
                        # a = random.randint(4,5)
                        a = particle.pos
                        particle.localPop = Swarm(3, s, mAgent.graph[a], env, [env.ts_ids[tsIndex]])
                        tsIndex += 1

                    [N, r, s, savedFile] = MAXQ(a, s, mainSwarm.population)

                    tsIndex = 0
                    for particle in mainSwarm.population:
                        #mAgent.action[env.ts_ids[tsIndex]] = particle.localPop.gbestPos
                        encodeS = env.encode(s[env.ts_ids[tsIndex]], env.ts_ids[tsIndex])
                        mAgent.action[env.ts_ids[tsIndex]] = mAgent.greedAct(particle.pos,encodeS, env)
                        env.traffic_signals[env.ts_ids[tsIndex]].time_since_last_phase_change = 20
                        env.traffic_signals[env.ts_ids[tsIndex]].next_action_time = mAgent.next_action_time[env.ts_ids[tsIndex]]
                        tsIndex += 1

                    env.start(mAgent.savedFile)

                    next_state, r, done, _ = env.step(mAgent.action, lastReward=mAgent.lastReward)
                    for ts in env.ts_ids:
                        encEnv = env.encode(next_state[ts], ts)
                        mAgent.rsum += r[ts]
                        mAgent.lastReward += r[ts]
                        mAgent.learnV(encEnv, r[ts], ts, env)
                        mAgent.next_action_time[ts] = copy.deepcopy(env.traffic_signals[ts].next_action_time)
                        mAgent.phase[ts] = copy.deepcopy(phases[ts][env.traffic_signals[ts].green_phase])
                        mAgent.phaseIndex = copy.deepcopy(env.traffic_signals[ts].green_phase)
                    mAgent.V_copy = mAgent.V.copy()
                    nonEs = copy.deepcopy(s)
                    mAgent.V_copy = mAgent.V.copy()
                    for ts in env.ts_ids:
                        mAgent.nonEncodeState[ts] = copy.deepcopy(s[ts])
                        s[ts] = env.encode(s[ts], ts)
                        evalResults = mAgent.evaluate(i, s[ts])
                        if s[ts] not in mAgent.C[i]:
                            mAgent.C[i][s[ts]] = [-100 for _ in range(mAgent.action_space + 1)]
                        if mAgent.C[i][s[ts]][a] == -100:
                            mAgent.C[i][s[ts]][a] = 0
                        mAgent.C[i][s[ts]][a] = (1 - mAgent.alpha) * mAgent.C[i][s[ts]][
                            a] + mAgent.alpha * mAgent.gamma ** N * evalResults
                    count += N
                    for particle in mainSwarm.population:
                        particle.optimize(mainSwarm, s, r[particle.ts_id], env.sim_step, mAgent.graph[particle.pos])
                    a = 6
                    mAgent.savedFile = env.save(path, -1)
                for ts in env.ts_ids:
                    mAgent.state[ts] = copy.deepcopy(s[ts])
                if env.sim_step >= args.seconds:
                    return [count, r, nonEs, mAgent.savedFile]

            return [count, r, nonEs, mAgent.savedFile]


    def select_max_action(tState, state, count, maxAction=3):
        eState = env.encode(state[ts], ts)

        if eState not in mAgent.V:
            # a = model(Variable(tState, volatile=True).type(torch.FloatTensor)).data.max(1)[1].view(1, 1)
            a = random.randint(0, 3)
            count[0] += 1
            return a
        else:
            Q = np.arange(0)
            possible_a = np.arange(0)

            temp = []

            for i in range(0, len(mAgent.V[eState])):
                temp.append(abs(mAgent.V[eState][i]))
            a2 = temp.index(max(temp))
            if eState not in mAgent.C[a2]:
                if a2 < 4:  # isprimitive
                    count[1] += 1
                    return a2
                else:
                    #a = model(Variable(tState, volatile=True).type(torch.FloatTensor)).data.max(1)[1].view(1, 1)
                    a = random.randint(0, 3)
                    count[2] += 1
                    return a
            elif eState in mAgent.C[a2]:
                count[3] += 1
                a = mAgent.C[a2][eState].index(max(mAgent.C[a2][eState]))
                if a > 3:
                    a = mAgent.graph[a].index(max(mAgent.graph[a]))
                return a


    def select_action(state, nonConvState, env, ts):
        global steps_done
        sample = random.random()
        eps_threshold = EPS_END + (EPS_START - EPS_END) * math.exp(-1. * steps_done / EPS_DECAY)
        steps_done += 1
        if sample > eps_threshold:
            # return argmaxQ
            a = model(Variable(state, volatile=True).type(torch.FloatTensor)).data.max(1)[1].view(1, 1)
            print("argmaxQ = ", a)
            return a
        else:
            # return random action
            # return torch.LongTensor([[random.randrange(2)]])
            # return random.randint(0,3)
            eState = env.encode(nonConvState[ts], ts)

            if eState in mAgent.V:
                a = mAgent.V[eState].index(max(mAgent.V[eState][0:3]))
                if a > 3:
                    a = max(mAgent.graph[a])
                print("mAgentV = ", a)
                return a
            else:
                return random.randint(0, 3)


    # def select_best(state):
    # return model(Variable(state, volatile=True).type(torch.FloatTensor)).data.max(1)[1].view(1, 1)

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

    count = [0, 0, 0, 0]
    def run_episode(e, environment, initialState):
        # state = env.encode(initialState['t'],'t')
        # state = {ts: env.encode(initialState[str(ts)],str(ts)) for ts in env.traffic_signals.keys()}
        state = {ts: initialState[str(ts)] for ts in env.traffic_signals.keys()}

        done = {'__all__': False}
        infos = []
        last_reward = 0
        steps = 0

        # MAXQ(6, mAgent.state)
        while not done['__all__']:
            MAXQ(6, mAgent.state, mainSwarm.population)
            env.start(mainFile)
            for i in range(0, 20):
                action = {}
                for ts in env.ts_ids:
                    env.traffic_signals[ts].next_action_time = mainStates[ts]["next_action_time"]
                    env.traffic_signals[ts].green_phase = mainStates[ts]["green_phase"]
                    #action[str(ts)] = select_action(torch.FloatTensor([state[str(ts)]]), state, environment, ts)
                    action[ts] = select_max_action(torch.FloatTensor([state[str(ts)]]),state,count)
                    environment.traffic_signals[ts].time_since_last_phase_change = 20
                next_state, reward, done, _ = environment.step(action, last_reward)

                # negative reward when attempt ends
                # if done:
                #     reward = -10
                for ts in env.traffic_signals.keys():
                    memory.push((torch.FloatTensor([state[str(ts)]]),
                                 torch.LongTensor([[action[str(ts)]]]),  # action is already a tensor
                                 torch.FloatTensor([next_state[str(ts)]]),
                                 # torch.FloatTensor([env.encode(next_state[str(ts)],str(ts))]),
                                 torch.FloatTensor([reward[str(ts)]])))

                learn()

                # state = env.encode(next_state['t'],'t')
                # state = {ts: env.encode(next_state[str(ts)],str(ts)) for ts in env.traffic_signals.keys()}
                state = {ts: next_state[str(ts)] for ts in env.traffic_signals.keys()}

                steps += 1
                # last_reward = reward['t']
                last_reward = 0
                for ts in env.ts_ids:
                    mAgent.state[ts] = copy.deepcopy(env.encode(state[ts], ts))
                    last_reward += reward[str(ts)]
                totalReward.append(last_reward)
                if done['__all__']:
                    # print("{2} Episode {0} finished after {1} steps".format(e, steps, '\033[92m' if steps >= 195 else '\033[99m'))
                    print("Episode {0} finished after {1} steps".format(e, steps))
                    # episode_durations.append(steps)
                    break
                env.save(path, 0)  # save to mainFile
                env.save(path, -1)
                for ts in env.ts_ids:
                    mainStates[ts] = {"state": s[ts], "phase": copy.deepcopy(env.getRYGState(ts)),
                                      "next_action_time": copy.deepcopy(env.traffic_signals[ts].next_action_time),
                                      "green_phase": copy.deepcopy(env.traffic_signals[ts].green_phase),
                                      "phase_index": copy.deepcopy(phases[ts][env.traffic_signals[ts].green_phase])}


    # def select_best(state):
    #        return model(Variable(state, volatile=True).type(torch.FloatTensor)).data.max(1)[1].view(1, 1) # %% TRAIN THE MODEL
    #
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

        # backpropagation of loss to NN
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


    EPISODES = args.runs  # number of episodes
    # establish the environment
    # env = gym.make('CartPole-v0')

    for e in range(EPISODES):
        run_episode(e, env, initial_states)
        initial_states = env.reset()
        s, r, done, _ = env.step(action=mAgent.action, lastReward=0)
        mAgent.savedFile = env.save(path, -1)
        mainFile = env.save(path, 0)
        mainStates = {}
        for ts in env.ts_ids:
            mainStates[ts] = {"state": s[ts], "phase": copy.deepcopy(env.getRYGState(ts)),
                              "next_action_time": copy.deepcopy(env.traffic_signals[ts].next_action_time),
                              "green_phase": copy.deepcopy(env.traffic_signals[ts].green_phase),
                              "phase_index": copy.deepcopy(phases[ts][env.traffic_signals[ts].green_phase])}

        for ts in env.ts_ids:
            encEnv = env.encode(s[ts], ts)
            mAgent.rsum += r[ts]
            mAgent.lastReward = r[ts]
            mAgent.learnV(encEnv, r[ts], ts, env)
            mAgent.next_action_time[ts] = copy.deepcopy(env.traffic_signals[ts].next_action_time)
            mAgent.phase[ts] = copy.deepcopy(phases[ts][env.traffic_signals[ts].green_phase])
            mAgent.phaseIndex = copy.deepcopy(env.traffic_signals[ts].green_phase)
        for ts in env.ts_ids:
            mAgent.nonEncodeState[ts] = s[ts]
            mAgent.state[ts] = env.encode(s[ts], ts)
        mAgent.V_copy = mAgent.V.copy()
        print('Done with episode ', e)
    print('Complete')
    plt.plot(totalReward)
    plt.show()

    # output = r'C:\Users\ashle\PycharmProjects\dqnpso\trainedAgents\3-intersection\maxqpso\dmaxqlearning' + str(
    #     args.seconds) + 'steps_' + experiment_time + '.pt'
    # open(output, "x")
    # with open(output, 'wb') as f:
    #     torch.save(model, f)
    env.close()
    testEnv = SumoEnvironment(
        net_file=args.net,
        route_file=args.route,
        out_csv_name=out_csv,
        use_gui=args.gui,
        num_seconds=1800,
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
    model.eval()
    steps_done = 0
    count = [0, 0, 0, 0]
    while not done["__all__"]:
        # action = {'t': select_best(torch.FloatTensor([s]))}
        action = {}
        for ts in testEnv.ts_ids:
            # with torch.no_grad():
            #     a = model(torch.FloatTensor(s[str(ts)]))
            #     a = torch.argmax(a)
            #     num = a.item()
            #     action[ts] = num
            # action[str(ts)] = select_action(torch.FloatTensor([s[str(ts)]]), s, testEnv, ts)
            action[ts] = select_max_action(torch.FloatTensor([s[str(ts)]]), s, count)
            testEnv.traffic_signals[ts].time_since_last_phase_change = 20
        # action = {ts: select_best(torch.FloatTensor([s[str(ts)]])) for ts in env.traffic_signals.keys()}
        state, r, done, _ = testEnv.step(action=action, lastReward=last_reward)
        s = {}
        for ts in testEnv.ts_ids:
            last_reward += r[str(ts)]
            # s[str(ts)] = testEnv.encode(state[str(ts)],str(ts))
            s[str(ts)] = copy.deepcopy(state[str(ts)])
    print("Rand = ", count[0], " primitive = ", count[1], " randomV = ", count[2], " completion = ", count[3])
    testEnv.save_csv(out_csv, 1)
    testEnv.close()