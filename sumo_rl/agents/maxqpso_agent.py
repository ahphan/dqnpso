import numpy as np
import random
import copy

pPhi = 1.5 #prev 1.5
gPhi = 1.5

class MAXQPSOAgent:
    def __init__(self,starting_state, state_space, action_space, alpha = 0.5,gamma = 0.95):
        self.state = starting_state
        self.action = None
        self.alpha = 0.5
        self.gamma = 0.95
        self.rsum = 0
        self.done = False
        not_pr_acts = 1 + 2 # root + n/s + e/w
        self.state_space = state_space
        self.action_space = action_space.n + not_pr_acts
        self.savedState = None
        self.next_action_time = {}
        self.lastReward = 0
        self.phase = {}
        self.phaseIndex = {}
        #self.V = {self.state: [0 for _ in range(self.action_space+1)]}
        #self.C = [{self.state: [0 for _ in range(self.action_space+1)]} for _ in range(self.action_space)]
        self.V = {}
        self.C = {}
        #self.C = np.zeros((action_space.n, state_space.n, action_space.n))
        #self.V_copy = self.V.copy()
        self.V_copy = {}

        nsStraight = self.nsStraight = 0
        nsTurn = self.nsTurn = 1
        ewStraight = self.ewStraight = 2
        ewTurn = self.ewTurn = 3
        ns = self.northsouth = 4
        ew = self.eastwest = 5
        self.root = 6

        self.graph = [
            set(), # nsStraight
            set(), # nsTurn
            set(), # ewStraight
            set(), # ewTurn
            [nsStraight, nsTurn], # north/south -> nsStraight, nsTurn
            [ewStraight, ewTurn], # east/west -> ewStraight, ewTurn
            [ns, ew], # root -> ns, ew
        ]

    def learnV(self, next_state, reward, ts, done = False):
        if next_state not in self.V[ts]:
            self.V[ts][next_state] = [0 for _ in range(self.action_space +1)]

        s = self.state[ts]
        if s not in self.V[ts]:
            self.V[ts][s] = [0 for _ in range(self.action_space+1)]
        a = self.action[ts]
        if self.V[ts][s][a] == -10:
            self.V[ts][s][a] = 0
        self.V[ts][s][a] = (1 - self.alpha) * self.V[ts][s][a] + self.alpha * reward

    def is_primitive(self, act):
        if act <= 3:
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
        # elif a == 4 or a == 5:
        #     return True

    def evaluate(self, act, s):
        if self.is_primitive(act):
            return self.V_copy[s][act]
        else:
            if s not in self.V_copy:
                self.V_copy[s] = [0 for _ in range(self.action_space + 1)]

            for j in self.graph[act]:
                self.V_copy[s][j] = self.evaluate(j, s)
        Q = np.arange(0)
        for a2 in self.graph[act]:
            Q = np.concatenate((Q, [self.V_copy[s][a2]]))
        max_arg = np.argmax(Q)
        return self.V_copy[s][max_arg]

    def greed_act(self,act, s):
        e = 0.001
        Q = np.arange(0)
        possible_a = np.arange(0)

        for act2 in self.graph[act]:
            if s in self.V and s in self.C[act]:
                if self.is_primitive(act2):
                    Q = np.concatenate((Q,[self.V[s][act2] + self.C[act][s][act2]]))
                    possible_a = np.concatenate((possible_a, [act2]))
                max_arg = np.argmax(Q)
                if np.random.rand(1) < e:
                    return np.random.choice(possible_a)
                else:
                    return possible_a[max_arg]
        return np.random.choice(self.graph[act])

    def maxAction(self, state, maxAction):
        if state not in self.V:
            action = random.randint(0,maxAction)
            print("RANDOM ACTION " + str(action))
            return action
        else:
            Q = np.arange(0)
            possible_a = np.arange(0)
            temp = []
            for i in range(0,len(self.V[state])):
                temp.append(abs(self.V[state][i]))
            #small = max(self.V[state])
            a2 = temp.index(max(temp))
            if state not in self.C[a2]:
                if self.is_primitive(a2):

                    print("PRIMITIVE ACTION " + str(a2))
                    print(self.V[state])
                    return a2
                else:
                    graphLen = len(self.graph[a2]) - 1
                    a3 = random.randint(0, graphLen)
                    return self.graph[a2][a3]
            elif state in self.C[a2]:
                print("MAX GRAPH ACTION " + str(a2))
                return self.C[a2][state].index(max(self.C[a2][state])) #return best action
            # elif self.is_primitive(a2):
            #         print("PRIMITIVE ACTION " + str(a2))
            #         return a2

class Particle():
    def __init__(self, startState, num, encodedPos, env, maxAction, agent_id):
        self.pos = []
        randPos = []
        self.velocity = []
        for i in range(0,maxAction):
            self.pos.append(0)
            randPos.append(random.uniform(0,1))
            self.velocity.append(random.uniform(0,1))
        self.binPos(randPos)
        self.encodedPos = encodedPos
        self.savedState = startState
        self.ID = num
        self.bestPos = self.pos[:]
        self.bestEncodedPos = None
        self.bestReward = -100
        self.cumulativeReward = 0
        self.completed = 0
        self.lastReward = 0

        self.env = {"phase": env.traffic_signals[agent_id].all_phases[0].state,
                    "next_action_time": copy.deepcopy(env.traffic_signals[agent_id].next_action_time),
                    "green_phase": copy.deepcopy(env.traffic_signals[agent_id].green_phase),
                    "time_since_last_phase_change": copy.deepcopy(
                        env.traffic_signals[agent_id].time_since_last_phase_change)}

    def resetPbest(self, maxAction):
        self.bestPos = []
        for i in range(0, maxAction):
            self.bestPos.append(random.uniform(0, 1))
        # self.bestPos = [random.uniform(0,1),random.uniform(0,1),random.uniform(0,1),random.uniform(0,1)]
        self.bestReward = -100
        self.bestEncodedPos = None

    def encodePos(self, pos, maxAction):
        arr = []
        for i in range(0, maxAction):
            arr.append(0)
        # arr = [0, 0, 0, 0]
        arr[pos[0]] = 1
        return arr

    def binPos(self, randPos):
        self.pos[randPos.index(max(randPos))] = 1

    def optimize(self, swarm, minPos, maxPos, state, reward, ts, maxAction):
        inertiaW = 0.3 - ((0.3 - 0.1) / 1200) * ts

        if (reward > self.bestReward and reward != 0 ): # ts > 20 fitness function
            self.bestPos = copy.deepcopy(self.velocity)
            self.bestEncodedPos = copy.deepcopy(self.encodedPos)
            self.bestReward = copy.deepcopy(reward)

            if (reward > swarm.gbestReward):
                swarm.setBest(self.velocity, self.encodedPos, reward)

        rp = random.uniform(0,1)
        rg = random.uniform(0,1)
        self.encodedPos = state
        for i in range(0,len(self.velocity)):
            self.velocity[i] = inertiaW * self.velocity[i] + pPhi * rp * (self.bestPos[i] - self.velocity[i]) + gPhi * rg * (swarm.gbestPos[i] - self.velocity[i])
        dPos = []
        for i in range(0,maxAction + 1):
            dPos.append(0)

        dPos[self.velocity.index(max(self.velocity))] = 1
        self.pos = dPos[:]


class Swarm():
    def __init__(self, popsize, minGreen, maxGreen, startState, encodedPos, env, maxAction, agent_id):
        self.population = []
        self.gbestPos = None
        self.gbestEncodedPos = None
        self.gbestReward = -100

        for i in range(popsize):
            self.population.append(Particle(startState, i, encodedPos, env,maxAction,agent_id))
            #print("Particle ", i, " Phase: ", self.population[i].env["phase"], "next_action_time: ",
                  #self.population[i].env["next_action_time"], "Green phase: ", self.population[i].env["green_phase"])

    def resetGbest(self,maxAction):
        self.gbestPos = []
        for i in range(0,maxAction):
            self.gbestPos.append(random.uniform(0,1))
        self.gbestReward = -100
        self.gbestEncodedPos = None

    def encodePos(self,pos, maxAction):
        arr = []
        for i in range(0, maxAction+1):
            arr.append(0)
        arr[pos[0]] = 1
        return arr

    def setBest(self, pos, encodedPos, reward):
        self.gbestPos = copy.deepcopy(pos)
        self.gbestReward = copy.deepcopy(reward)
        self.gbestEncodedPos = copy.deepcopy(encodedPos)


class localSwarm():
    def __init__(self, popsize, minGreen, maxGreen, startState, encodedPos, env, actionSpace, agent_id):
        self.population = []
        self.gbestPos = None
        self.gbestEncodedPos = None
        self.gbestReward = -100

        for i in range(popsize):
            self.population.append(localParticle(startState, i, encodedPos, env, actionSpace,agent_id))
            #print("Particle ", i, " Phase: ", self.population[i].env["phase"], "next_action_time: ",
                  #self.population[i].env["next_action_time"], "Green phase: ", self.population[i].env["green_phase"])

    def resetGbest(self,maxAction):
        self.gbestPos = []
        for i in range(0,maxAction+1):
            self.gbestPos.append(random.uniform(0,1))
        self.gbestReward = -100
        self.gbestEncodedPos = None

    def encodePos(self,pos, maxAction):
        arr = []
        for i in range(0, maxAction+1):
            arr.append(0)
        arr[pos[0]] = 1
        return arr

    def setBest(self, pos, encodedPos, reward):
        self.gbestPos = copy.deepcopy(pos)
        self.gbestReward = copy.deepcopy(reward)
        self.gbestEncodedPos = copy.deepcopy(encodedPos)

class localParticle():
    def __init__(self, startState, num, encodedPos, env, actionSpace, agent_id):
        self.pos = []
        randPos = []
        self.velocity = []
        for i in range(0, len(env.ts_ids)):
            self.pos.append(0)
            randPos.append(random.uniform(0,1))
            self.velocity.append(random.uniform(0,1))
        self.binPos(randPos)
        self.encodedPos = encodedPos
        self.savedState = startState
        self.ID = num
        self.bestPos = self.pos[:]
        self.bestEncodedPos = None
        self.bestReward = -100
        self.cumulativeReward = 0
        self.completed = 0
        self.lastReward = 0

        self.env = {}
        for ts in env.ts_ids:
            self.env[ts] = {"phase": env.traffic_signals[ts].all_phases[0].state,
                    "next_action_time": copy.deepcopy(env.traffic_signals[ts].next_action_time),
                    "green_phase": copy.deepcopy(env.traffic_signals[ts].green_phase),
                    "time_since_last_phase_change": copy.deepcopy(
                        env.traffic_signals[ts].time_since_last_phase_change)}

    def binPos(self, randPos):
        self.pos[randPos.index(max(randPos))] = 1

    def resetPbest(self,maxAction):
        self.bestPos = []
        for i in range(0,maxAction+1):
            self.bestPos.append(random.uniform(0,1))
        #self.bestPos = [random.uniform(0,1),random.uniform(0,1),random.uniform(0,1),random.uniform(0,1)]
        self.bestReward = -100
        self.bestEncodedPos = None

    def optimize(self, swarm, minPos, maxPos, state, reward, ts, maxAction):
        inertiaW = 0.3 - ((0.3 - 0.1) / 1200) * ts

        if (reward > self.bestReward and reward != 0 ): # ts > 20 fitness function
            self.bestPos = copy.deepcopy(self.velocity)
            self.bestEncodedPos = copy.deepcopy(self.encodedPos)
            self.bestReward = copy.deepcopy(reward)

            if (reward > swarm.gbestReward):
                swarm.setBest(self.velocity, self.encodedPos, reward)

        rp = random.uniform(0,1)
        rg = random.uniform(0,1)
        self.encodedPos = state
        for i in range(0,len(self.velocity)):
            self.velocity[i] = inertiaW * self.velocity[i] + pPhi * rp * (self.bestPos[i] - self.velocity[i]) + gPhi * rg * (swarm.gbestPos[i] - self.velocity[i])
        dPos = []
        for i in range(0,len(maxAction)):
            dPos.append(0)

        dPos[self.velocity.index(max(self.velocity))] = 1
        self.pos = dPos[:]