import numpy as np
import random
from sumo_rl.exploration.epsilon_greedy import EpsilonGreedy
import copy
#inertiaW = 0.9 # 0.4 - 0.9 for best results
#inertiaW = 0.9
pPhi = 1.5 #prev 1.5
gPhi = 1.5
#gPhi = 2.5
class Particle():
    def __init__(self, startState, num, encodedPos, env, maxAction,agent_id):
        #self.pos = random.randint(0,3)
        self.pos=[]
        randPos = []
        self.velocity = []
        for i in range(0,maxAction+1 ):
            self.pos.append(0)
            randPos.append(random.uniform(0,1))
            self.velocity.append(random.uniform(0,1))
        #self.pos = [0, 0, 0, 0]
        #randPos = [random.uniform(0,1),random.uniform(0,1),random.uniform(0,1),random.uniform(0,1)]
        self.binPos(randPos)
        self.encodedPos = encodedPos
        #self.encodedPos[0:4] = self.encodePos(self.pos)
        self.savedState = startState
        self.ID = num
        #self.velocity = [random.uniform(0,1),random.uniform(0,1),random.uniform(0,1),random.uniform(0,1)]
        self.bestPos = self.pos[:]
        self.bestEncodedPos = None
        self.bestReward = -100
        self.cumulativeReward = 0
        self.completed = 0
        self.lastReward = 0
        self.env = {"phase": env.traffic_signals[agent_id].all_phases[0].state,
                    "next_action_time": copy.deepcopy(env.traffic_signals[agent_id].next_action_time),
                    "green_phase": copy.deepcopy(env.traffic_signals[agent_id].green_phase),
                    "time_since_last_phase_change": copy.deepcopy(env.traffic_signals[agent_id].time_since_last_phase_change)}

    def resetPbest(self,maxAction):
        self.bestPos = []
        for i in range(0,maxAction+1):
            self.bestPos.append(random.uniform(0,1))
        #self.bestPos = [random.uniform(0,1),random.uniform(0,1),random.uniform(0,1),random.uniform(0,1)]
        self.bestReward = -100
        self.bestEncodedPos = None

    def encodePos(self, pos, maxAction):
        arr = []
        for i in range(0,maxAction+1):
            arr.append(0)
        #arr = [0, 0, 0, 0]
        arr[pos[0]] = 1
        return arr

    def binPos(self, randPos):
        self.pos[randPos.index(max(randPos))] = 1


    def optimize(self, swarm, minPos, maxPos, state, reward, ts, maxAction):
        #inertiaW = 0.3 - ((0.3 - 0.1) / 1200) * ts
        inertiaW = 0.3 - ((0.3 - 0.1) / 1200) * ts
        #prev = 0.9 - 0.7
        #print('timestep ' + str(ts) + ' w = ' + str(inertiaW))
        if (reward > self.bestReward and reward != 0 ): # ts > 20 fitness function
            #self.bestPos = self.pos
            self.bestPos = copy.deepcopy(self.velocity)
            self.bestEncodedPos = copy.deepcopy(self.encodedPos)
            self.bestReward = copy.deepcopy(reward)

            if (reward > swarm.gbestReward):
                #swarm.setBest(self.pos, self.encodedPos, reward)
                swarm.setBest(self.velocity, self.encodedPos, reward)

        rp = random.uniform(0,1)
        rg = random.uniform(0,1)
        self.encodedPos = state
        for i in range(0,len(self.velocity)):
            #self.velocity[i] = round(inertiaW * self.velocity[i] + pPhi * rp * (self.bestPos[i] - self.pos[i]) + gPhi * rg * (swarm.gbestPos[i] - self.pos[i]))
            self.velocity[i] = inertiaW * self.velocity[i] + pPhi * rp * (self.bestPos[i] - self.velocity[i]) + gPhi * rg * (swarm.gbestPos[i] - self.velocity[i])
        dPos = []
        for i in range(0,maxAction + 1):
            dPos.append(0)
        #dPos = [0,0,0,0]
        #self.pos = self.pos + self.velocity
        #self.pos = [sum(x) for x in zip(self.pos, self.velocity)]
        dPos[self.velocity.index(max(self.velocity))] = 1
        self.pos = dPos[:]

        # while (self.pos > maxPos or self.pos < minPos):
        #     rp = random.uniform(0, 1)
        #     rg = random.uniform(0, 1)
        #     oldVelocity = self.velocity
        #
        #     newVelocity = round(inertiaW * oldVelocity + pPhi * rp * (
        #                 self.bestPos - self.pos) + gPhi * rg * (swarm.gbestPos - self.pos))
        #     newPos = round(self.pos + newVelocity)
        #     if (newPos >= minPos and newPos <= maxPos):
        #         self.velocity = newVelocity
        #         self.pos = round(self.pos + self.velocity)


class Swarm():
    def __init__(self, popsize, minGreen, maxGreen, startState, encodedPos, env, maxAction, agent_id):
        self.population = []
        self.gbestPos = None
        self.gbestEncodedPos = None
        self.gbestReward = -100

        for i in range(popsize):
            #self.population.append(Particle(startState,i,encodedPos[i], env[i]))
            self.population.append(Particle(startState, i, encodedPos, env,maxAction,agent_id))
            #print("Particle ", i, " Phase: ", self.population[i].env["phase"], "next_action_time: ",
                  #self.population[i].env["next_action_time"], "Green phase: ", self.population[i].env["green_phase"])

    def resetGbest(self,maxAction):
        self.gbestPos = []
        for i in range(0,maxAction+1):
            self.gbestPos.append(random.uniform(0,1))
        #self.gbestPos = [random.uniform(0,1),random.uniform(0,1),random.uniform(0,1),random.uniform(0,1)]
        self.gbestReward = -100
        self.gbestEncodedPos = None

    def encodePos(self,pos, maxAction):
        arr = []
        for i in range(0,maxAction+1):
            arr.append(0)
        #arr = [0,0,0,0]
        arr[pos[0]] = 1
        return arr

    def setBest(self, pos, encodedPos, reward):
        self.gbestPos = copy.deepcopy(pos)
        self.gbestReward = copy.deepcopy(reward)
        self.gbestEncodedPos = copy.deepcopy(encodedPos)

class QLPSOAgent:

    def __init__(self, starting_state, state_space, action_space, alpha=0.5, gamma=0.95, exploration_strategy=EpsilonGreedy()):
        self.prevState = None
        self.state = starting_state
        self.state_space = state_space
        self.action_space = action_space
        self.action = None
        self.alpha = alpha
        self.gamma = gamma
        self.q_table = {self.state: [0 for _ in range(action_space.n)]}
        self.exploration = exploration_strategy
        self.acc_reward = 0

    def setState(self,state):
        self.prevState = state

    def act(self):
        self.action = self.exploration.choose(self.q_table, self.state, self.action_space)
        return self.action

    def nextAct(self, nextState):
        self.action = self.exploration.choose(self.q_table, nextState, self.action_space)
        return self.action

    def learn(self, next_state, reward, done=False):
        if next_state not in self.q_table:
            self.q_table[next_state] = [0 for _ in range(self.action_space.n)]


        s = self.state
        if s not in self.q_table:
            self.q_table[s] = [0 for _ in range(self.action_space.n)]
        s1 = next_state
        a = self.action
        m = max(self.q_table[s1])
        print(self.q_table[s][a])
        p1 = reward + self.gamma* m - self.q_table[s][a]
        self.q_table[s][a] = self.q_table[s][a] + self.alpha*p1
        self.state = s1
        self.acc_reward += reward

    def maxAction(self, state, maxAction, count):
        if state not in self.q_table:
            count[0] += 1
            return random.randint(0,maxAction)
        else:
            count[1] += 1
            return max(self.q_table[state]) #return best action

# import numpy as np
# import random
# from sumo_rl.exploration.epsilon_greedy import EpsilonGreedy
#
# #inertiaW = 0.9 # 0.4 - 0.9 for best results
# pPhi = 1.5
# gPhi = 1.5
# class Particle():
#     def __init__(self, startState, num, encodedPos, env):
#         self.pos = random.randint(0,3)
#         self.encodedPos = encodedPos
#         #self.encodedPos[0:4] = self.encodePos(self.pos)
#         self.savedState = startState
#         self.ID = num
#         self.velocity = random.randint(0,3)
#         self.bestPos = self.pos
#         self.bestEncodedPos = None
#         self.bestReward = 0.0
#         self.cumulativeReward = 0
#         self.completed = 0
#         self.env = env
#
#     def encodePos(self, pos):
#         arr = [0, 0, 0, 0]
#         arr[pos[0]] = 1
#         return arr
#
#     def optimize(self, swarm, minPos, maxPos, state, reward,ts):
#         #inertiaW = 0.9 - ((0.9 - 0.5) / 1200) * ts
#         if (reward < self.bestReward): #fitness function
#             self.bestPos = self.pos
#             self.bestEncodedPos = self.encodedPos
#             self.bestReward = reward
#
#             if (reward < swarm.gbestReward):
#                 swarm.setBest(self.pos, self.encodedPos, reward)
#
#         rp = random.uniform(0,1)
#         rg = random.uniform(0,1)
#         self.encodedPos = state
#         #for i in range(0,len(self.velocity)):
#         self.velocity = round(inertiaW * self.velocity + pPhi * rp * (self.bestPos - self.pos) + gPhi * rg * (swarm.gbestPos - self.pos))
#         self.pos = self.pos + self.velocity
#
#         while (self.pos > maxPos or self.pos < minPos):
#             rp = random.uniform(0, 1)
#             rg = random.uniform(0, 1)
#             oldVelocity = self.velocity
#
#             newVelocity = round(inertiaW * oldVelocity + pPhi * rp * (
#                         self.bestPos - self.pos) + gPhi * rg * (swarm.gbestPos - self.pos))
#             newPos = round(self.pos + newVelocity)
#             if (newPos >= minPos and newPos <= maxPos):
#                 self.velocity = newVelocity
#                 self.pos = round(self.pos + self.velocity)
#
#
# class Swarm():
#     def __init__(self, popsize, minGreen, maxGreen, startState, encodedPos, env):
#         self.population = []
#         self.gbestPos = None
#         self.gbestEncodedPos = None
#         self.gbestReward = 0.0
#
#         for i in range(popsize):
#             self.population.append(Particle(startState,i,encodedPos, env))
#
#     def encodePos(self,pos):
#         arr = [0,0,0,0]
#         arr[pos[0]] = 1
#         return arr
#
#     def setBest(self, pos, encodedPos, reward):
#         self.gbestPos = pos
#         self.gbestReward = reward
#         self.gbestEncodedPos = encodedPos
#
# class QLPSOAgent:
#
#     def __init__(self, starting_state, state_space, action_space, alpha=0.5, gamma=0.95, exploration_strategy=EpsilonGreedy()):
#         self.prevState = None
#         self.state = starting_state
#         self.state_space = state_space
#         self.action_space = action_space
#         self.action = None
#         self.alpha = alpha
#         self.gamma = gamma
#         self.q_table = {self.state: [0 for _ in range(action_space.n)]}
#         self.exploration = exploration_strategy
#         self.acc_reward = 0
#
#     def setState(self,state):
#         self.prevState = state
#
#     def act(self):
#         self.action = self.exploration.choose(self.q_table, self.state, self.action_space)
#         return self.action
#
#     def nextAct(self, nextState):
#         self.action = self.exploration.choose(self.q_table, nextState, self.action_space)
#         return self.action
#
#     def learn(self, next_state, reward, done=False):
#         if next_state not in self.q_table:
#             self.q_table[next_state] = [0 for _ in range(self.action_space.n)]
#
#         s = self.state
#         s1 = next_state
#         a = self.action
#         self.q_table[s][a] = self.q_table[s][a] + self.alpha*(reward + self.gamma*max(self.q_table[s1]) - self.q_table[s][a])
#         self.state = s1
#         self.acc_reward += reward
#
#     def maxAction(self, state):
#         if state not in self.q_table:
#             return random.randint(0, 3)
#         else:
#             return max(self.q_table[state])  # return best action