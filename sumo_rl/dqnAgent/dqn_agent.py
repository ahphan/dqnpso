import tensorflow as tf
import numpy as np
from tensorflow.python.keras import Sequential
from tensorflow.python.keras.layers import Dense
from tensorflow.python.keras.layers import Activation
import torch
import torch.nn as nn

class DQNAgent:
    """
    DQN Agent

    The agent that explores the game and learns how to play by learning how
    to predict the expected long-term return, the Q-value, given a state-action
    pair
    """
    def __init__(self):
        self.q_net = self._build_dqn_model()
        self.target_q_net = self._build_dqn_model()

    @staticmethod
    def _build_dqn_model():
        """
        Builds a deep neural network which predicts the Q-values for
        all possible actions given a state. The input should have the
        shape of the state, and the output should have the same shape
        as the action space since we want 1 Q-value per possible action

        :return: Q network
        """
        # q_net = Sequential()
        # q_net.add(Dense(21, use_bias = 1,
        #                 kernel_initializer = 'he_uniform'))
        # q_net.add(Activation('relu'))
        # q_net.add(Dense(64, use_bias = 1, kernel_initializer= 'he_uniform'))
        # q_net.add(Activation('relu'))
        # q_net.add(Dense(64, use_bias = 1, kernel_initializer= 'he_uniform'))
        # q_net.compile(optimizer = tf.optimizers.Adam(learning_rate = 0.001),loss ='mse')
        q_net = nn.Sequential(nn.Linear(21,64), nn.ReLU(), nn.Linear(64,64), nn.ReLU(), nn.Linear(64,4))
        return q_net

    def random_policy(self, state):
        """
        Outputs a random action

        :param state: not used
        :return: action
        """

        return np.random.randint(0,4)

    def collect_policy(self,state):
        """
        Similar to policy but with some randomness to encourage exploration
        :param state: the game state
        :return: action
        """
        if np.random.random() < 0.1:
            return self.random_policy(state)
        return self.policy(state)

    def policy(self, state):
        """
        Takes a state from the game environment and returns an action
        that has the highest Q-value and should be taken as the next step.

        :param state: the current game environment state
        :return: an action
        """

        state_input = torch.from_numpy(state[None, :])
        action_q = self.target_q_net(state_input)
        action = torch.argmax(action_q)
        return action

    def update_target_network(self):
        """
        Updates the current target_q_network with the q_net which brings
        all the training in the q_net to the target_q_net.

        :return:
        """
        self.target_q_net.set_weights(self.q_net.get_weights())

    def train(self, batch):
        """
        Trains the underlying network with a batch of gameplay experiences
        to help it better predict the Q-values

        :param batch: a batch of gameplay experiences
        :return: training loss
        """

        state_batch, next_state_batch, action_batch, reward_batch, done_batch \
            = batch
        current_q = self.q_net(torch.from_numpy(state_batch)).cpu().detach().numpy()
        target_q = np.copy(current_q)
        next_q = self.target_q_net(torch.from_numpy(next_state_batch)).cpu().detach().numpy()
        max_next_q = np.amax(next_q, axis=1)
        for i in range(state_batch.shape[0]):
            target_q_val = reward_batch[i]
            if not done_batch[i]:
                target_q_val += 0.95 * max_next_q[i]
            target_q[i][action_batch[i]] = target_q_val
        training_history = self.q_net.train()

        loss = training_history.history['loss']
        return loss