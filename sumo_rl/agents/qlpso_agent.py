import numpy as np
import random
from sumo_rl.exploration.epsilon_greedy import EpsilonGreedy

inertiaW = 0.4 # 0.4 - 0.9 for best results
pPhi = 2
gPhi = 2
class Particle():
    def __init__(self,minGreen,maxGreen,startState,num,encodedPos):
        self.pos = [random.randint(0,3), random.randint(minGreen,maxGreen)]
        self.encodedPos = encodedPos
        #self.encodedPos[0:4] = self.encodePos(self.pos)
        self.savedState = startState
        self.ID = num
        self.velocity = [random.randint(0,3), random.randint(minGreen,maxGreen)]
        self.bestPos = self.pos
        self.bestEncodedPos = None
        self.bestReward = 0.0
        self.cumulativeReward = 0
        self.completed = 0

    def encodePos(self, pos):
        arr = [0, 0, 0, 0]
        arr[pos[0]] = 1
        return arr

    def optimize(self, swarmBest,minPos,maxPos):
        rp = random.uniform(0,1)
        rg = random.uniform(0,1)

        for i in range(0,len(self.velocity)):
            self.velocity[i] = round(inertiaW * self.velocity[i] + pPhi * rp * (self.bestPos[i] - self.pos[i]) + gPhi * rg * (swarmBest[i] - self.pos[i]))
            self.pos[i] = self.pos[i] + self.velocity[i]

            while (self.pos[i] > maxPos[i] or self.pos[i] < minPos[i]):
                rp = random.uniform(0, 1)
                rg = random.uniform(0, 1)
                self.velocity[i] = round(inertiaW * self.velocity[i] + pPhi * rp * (
                            self.bestPos[i] - self.pos[i]) + gPhi * rg * (swarmBest[i] - self.pos[i]))
                self.pos[i] = round(self.pos[i] + self.velocity[i])

class Swarm():
    def __init__(self, popsize, minGreen, maxGreen, startState,encodedPos):
        self.population = []
        self.gbestPos = None
        self.gbestReward = 0.0

        for i in range(popsize):
            self.population.append(Particle(minGreen, maxGreen,startState,i,encodedPos)) # TODO: add Particle function call

    def encodePos(self,pos):
        arr = [0,0,0,0]
        arr[pos[0]] = 1
        return arr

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

    def learn(self, next_state, reward, done=False):
        if next_state not in self.q_table:
            self.q_table[next_state] = [0 for _ in range(self.action_space.n)]

        s = self.state
        s1 = next_state
        a = self.action
        self.q_table[s][a] = self.q_table[s][a] + self.alpha*(reward + self.gamma*max(self.q_table[s1]) - self.q_table[s][a])
        self.state = s1
        self.acc_reward += reward
