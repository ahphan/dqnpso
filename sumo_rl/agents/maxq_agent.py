
import random
import numpy as np
import copy

gPhi = 1.5
pPhi = 1.5
class MAXQAgent:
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
        self.V = {}
        self.C = {}
        self.V_copy = {}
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
                    #if s[int(i)] in self.V and s[int(i)] in self.C[int(act2)]:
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

class Swarm():
    def __init__(self, popSize, startState, maxAction, env, ts):
        self.population = []
        self.gbestPos = None
        self.gbestReward = -100

        for i in range(popSize):
            if len(ts) > 1:
                tsI = ts[i]
            else:
                tsI = ts[0]
            self.population.append(Particle(startState, maxAction, i, env, tsI))

    def setBest(self,pos,reward):
        self.gbestPos = copy.deepcopy(pos)
        self.gbestReward = copy.deepcopy(reward)

class Particle():
    def __init__(self, startState, possibleActions, num, env, agent_id):
        self.pos = random.randint(min(possibleActions), max(possibleActions))
        self.velocity = random.randint(min(possibleActions), max(possibleActions))
        randPos = []
        # for i in range(0, len(possibleActions)):
        #     self.pos.append(0)
        #     randPos.append(random.uniform(0, 1))
        #     self.velocity.append(random.uniform(0,1))
        #self.encodedPos = encodedPos
        #self.pos[randPos.index(max(randPos))] = 1
        self.savedState = startState
        self.ID = num
        self.bestPos = self.pos
        self.bestReward = -100
        self.cumulativeReward = 0
        self.completed = 0
        self.lastReward = 0
        self.localPop = []
        self.ts_id = agent_id
        self.env = {"phase": env.traffic_signals[agent_id].all_phases[0].state,
                    "next_action_time": copy.deepcopy(env.traffic_signals[agent_id].next_action_time),
                    "green_phase": copy.deepcopy(env.traffic_signals[agent_id].green_phase),
                    "time_since_last_phase_change": copy.deepcopy(env.traffic_signals[agent_id].time_since_last_phase_change)}

    def optimize(self, swarm, state, reward, ts, maxAction):
        inertiaW = 0.3 - ((0.3 - 0.1) / 1200) * ts
        if (reward > self.bestReward and reward != 0):
            self.bestPos = copy.deepcopy(self.velocity)
            self.bestReward = copy.deepcopy(reward)
            if (reward > swarm.gbestReward):
                swarm.setBest(self.velocity, reward)

        rp = random.uniform(0,1)
        rg = random.uniform(0,1)


        self.velocity= inertiaW * self.velocity + pPhi * rp * (self.bestPos - self.velocity) + gPhi * rg * (swarm.gbestPos - self.velocity)

        # dPos = []
        # for i in range(0, maxAction):
        #     dPos.append(0)
        #
        # dPos[self.velocity.index(max(self.velocity))] = 1
        #self.pos = dPos[:]
        self.pos = round(self.pos + (self.velocity/3))

        if self.pos > 5:
            self.pos = 5
        elif self.pos < 5:
            self.pos = 4