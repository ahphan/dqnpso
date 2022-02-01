"""
Training loop

Trains the DQN agent by trial and error.
"""
from sumo_rl import SumoEnvironment
from sumo_rl.dqnAgent.dqn_agent import DQNAgent
from sumo_rl.dqnAgent.replay_buffer import ReplayBuffer
from datetime import datetime

def evaluate_training_result(env,agent):
    """
    Evaluates the performance of the current DQN agent by using it to
    play a few episodes of the game and then calculates the average reward
    it gets. The higher the average, the better the DQN agent performs

    :param env: the game environment
    :param agent: the DQN agent
    :return: average reward across episodes
    """
    total_reward = 0.0
    episodes_to_play = 2
    for i in range(episodes_to_play):
        state = env.reset()
        done = False
        episode_reward = 0.0
        while not done:
            action = agent.policy(state)
            next_state, reward, done, _ = env.step(action)
            episode_reward += reward
            state = next_state
        total_reward += episode_reward
    average_reward = total_reward/episodes_to_play
    return average_reward

def collect_gameplay_experiences(env, agent, buffer):
    """
    Collects gameplay experiences by playing env with the instructions
    produced by the agent and stores the gameplay experiences in buffer.

    :param env: the game environment
    :param agent: the DQN agent
    :param buffer: the replay buffer
    :return: None
    """
    state = env.reset()
    max_step = 1000
    for step in range(max_step):
        action = agent.collect_policy(state)
        next_state, reward, done, _ = env.step(action)
        buffer.store_gameplay_experience(state, next_state, reward, action, done)
        state = next_state

def train_model(max_episodes = 1):
    """
    Trains a DQN agent to perform traffic light control

    :return: None
    """

    agent = DQNAgent()
    buffer = ReplayBuffer()
    env = SumoEnvironment(net_file=r"C:\Users\ashle\PycharmProjects\sumo-rl\sumo-rl\nets\2way-single-intersection\single-intersection.net.xml",
                                    route_file=r"C:\Users\ashle\PycharmProjects\sumo-rl\sumo-rl\nets\2way-single-intersection\single-intersection-vhvh.rou.xml",
                                    out_csv_name='outputs/2way-single-intersection/dqn',
                                    single_agent=True,
                                    use_gui=False,
                                    num_seconds=100000,
                                    max_depart_delay=0)

    for episode_cnt in range(max_episodes):
        collect_gameplay_experiences(env,agent,buffer)
        gameplay_experience_batch = buffer.sample_gameplay_batch()
        loss = agent.train(gameplay_experience_batch)
        #print("So far the loss is {0}".format(loss))
        avg_reward = evaluate_training_result(env,agent)
        print('So far the performance is {0}'.format(avg_reward))
        if episode_cnt % 20 == 0:
            agent.update_target_network()
        experiment_time = datetime.now().strftime("%Y%m%d%H%M%S")
        out_csv = 'outputs/2way-single-intersection/dqn_' + experiment_time
        env.save_csv(out_csv, episode_cnt)
    print("No Bugs!")


train_model()