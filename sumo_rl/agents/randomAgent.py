import random

class randAgent:

    def __init__(self, starting_state, state_space, action_space):
        self.state = starting_state
        self.state_space = state_space
        self.action_space = action_space
        self.action = None
        self.acc_reward = 0

    def act(self):
        #self.action = random.choice(self.action_space)
        self.action = int(self.action_space.sample())
        return self.action

    def learn(self, next_state, reward, done=False):
        s = self.state
        s1 = next_state
        a = self.action
        self.state = s1
        self.acc_reward += reward
