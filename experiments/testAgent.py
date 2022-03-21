import argparse
import os
import sys
import pickle
from datetime import datetime
import random
if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
else:
    sys.exit("Please declare the environment variable 'SUMO_HOME'")

import traci
from sumo_rl import SumoEnvironment
from sumo_rl.agents import QLAgent
from sumo_rl.exploration import EpsilonGreedy
import pickle

Qlearn = 1
maxAction = 3
file = '/Users/ashleyphan/PycharmProjects/psosumo/trainedAgents/2way-single-intersection/qlearning/qlearning_02122022-184907.pkl'
with open(file, 'rb') as f:
    ql_agents = pickle.load(f)

prs = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter,
                                  description="""Q-Learning Single-Intersection""")
prs.add_argument("-route", dest="route", type=str, default=r'/Users/ashleyphan/PycharmProjects/psosumo/nets/2way-single-intersection/2000-2way.rou.xml', help="Route definition xml file.\n")
prs.add_argument("-a", dest="alpha", type=float, default=0.1, required=False, help="Alpha learning rate.\n")
prs.add_argument("-g", dest="gamma", type=float, default=0.99, required=False, help="Gamma discount rate.\n")
prs.add_argument("-e", dest="epsilon", type=float, default=0.05, required=False, help="Epsilon.\n")
prs.add_argument("-me", dest="min_epsilon", type=float, default=0.005, required=False, help="Minimum epsilon.\n")
prs.add_argument("-d", dest="decay", type=float, default=1.0, required=False, help="Epsilon decay.\n")
prs.add_argument("-mingreen", dest="min_green", type=int, default=10, required=False, help="Minimum green time.\n")
prs.add_argument("-maxgreen", dest="max_green", type=int, default=30, required=False, help="Maximum green time.\n")
prs.add_argument("-gui", action="store_true", default=True, help="Run with visualization on SUMO.\n")
prs.add_argument("-fixed", action="store_true", default=True, help="Run with fixed timing traffic signals.\n")
prs.add_argument("-s", dest="seconds", type=int, default=2000, required=False, help="Number of simulation seconds.\n")
prs.add_argument("-r", dest="reward", type=str, default='wait', required=False, help="Reward function: [-r queue] for average queue reward or [-r wait] for waiting time reward.\n")
prs.add_argument("-runs", dest="runs", type=int, default=8, help="Number of runs.\n")
args = prs.parse_args()
experiment_time = datetime.now().strftime("%m%d%Y-%H%M%S")
if (args.fixed):
    out_csv = 'outputs/2way-single-intersection/fixedtest_'
elif Qlearn == 0:
    out_csv = 'outputs/2-intersection/qlpso/qlpsotest_' + experiment_time
else:
    out_csv = 'outputs/2way-single-intersection/qlearning/qltest'

for i in range(0,10):
    testEnv = SumoEnvironment(
                net_file=r'/Users/ashleyphan/PycharmProjects/psosumo/nets/2way-single-intersection/single-intersection.net.xml',
                route_file=args.route,
                out_csv_name=out_csv,
                use_gui=args.gui,
                num_seconds=args.seconds,
                min_green=args.min_green,
                max_green=args.max_green,
                fixed_ts=False,
                sumo_warnings=False)


    # done = {'__all__': False}
    # initial_states = testEnv.reset()
    # ql_agents['t'].state = initial_states
    # last_reward = 0
    # s = ql_agents['t'].state
    # while not done["__all__"]:
    #     action = ql_agents['t'].maxAction(testEnv.encode(s['t'], 't'),1)
    #     if (action < 0 or action > maxAction):
    #         action = random.randint(0,maxAction)
    #     s, r, done, _ = testEnv.step({'t': action }, last_reward)
    #     last_reward = r['t']
    # testEnv.save_csv(out_csv, 8)
    # testEnv.close()

    s = []
    done = {'__all__': False}
    initial_states = testEnv.reset()
    # for agent_id in ql_agents.keys():
    #     ql_agents[agent_id].state = initial_states[agent_id]
    #     s['t'] = ql_agents['t'].state
    if (args.fixed):
        last_reward = 0
        while not done["__all__"]:
            actions = random.randint(0,maxAction)
            s, r, done, _ = testEnv.step(action= {'t': actions}, lastReward=last_reward)
            last_reward = r['t']  # has two rewards, '1' and '2'
        testEnv.save_csv(out_csv, i)
        testEnv.close()
    else:
        ql_agents['t'].state = initial_states
        s = ql_agents['t'].state
        last_reward = 0
        while not done["__all__"]:
            # action = abs(ql_agents['t'].maxAction(testEnv.encode(s['t'], 't'),1))
            actions = {ts: ql_agents[ts].maxAction(testEnv.encode(s[ts], ts), 1) for ts in ql_agents.keys()}
            for agent_id in ql_agents.keys():
                actions[agent_id] = abs(actions[agent_id])
            s, r, done, _ = testEnv.step(action=actions, lastReward=last_reward)
            last_reward = sum(r[ts] for ts in testEnv.ts_ids)  # has two rewards, '1' and '2'
        testEnv.save_csv(out_csv, i)
        testEnv.close()