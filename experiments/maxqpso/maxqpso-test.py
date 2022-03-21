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
import copy
from sumo_rl.agents.maxqpso_agent import MAXQPSOAgent
from sumo_rl.agents.maxqpso_agent import Swarm
from sumo_rl.agents.maxqpso_agent import localSwarm

if __name__ == '__main__':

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
    prs.add_argument("-fixed", action="store_true", default=False, help="Run with fixed timing traffic signals.\n")
    prs.add_argument("-s", dest="seconds", type=int, default=1200, required=False, help="Number of simulation seconds.\n")
    prs.add_argument("-r", dest="reward", type=str, default='wait', required=False, help="Reward function: [-r queue] for average queue reward or [-r wait] for waiting time reward.\n")
    prs.add_argument("-runs", dest="runs", type=int, default=1, help="Number of runs.\n")
    args = prs.parse_args()
    experiment_time = datetime.now().strftime("%m%d%Y-%H%M%S")

#output = '/Users/ashleyphan/PycharmProjects/psosumo/trainedAgents/2way-single-intersection/maxqpso/maxqpso_' + experiment_time + '.pkl'
swarmsize = 2
file = '/trainedAgents/2way-single-intersection/maxqpso/maxqpso_03082022-231528.pkl'
with open(file, 'rb') as f:
    mAgent = pickle.load(f)
out_csv = 'outputs/2way-single-intersection/maxqpso/testMAXQPSO_'
for i in range(0,1):
    testEnv = SumoEnvironment(net_file=r'/nets/2way-single-intersection/single-intersection.net.xml',
                              route_file=args.route,
                              out_csv_name=out_csv,
                              use_gui=args.gui,
                              num_seconds=1200,
                              min_green=args.min_green,
                              max_green=args.max_green,
                              fixed_ts=args.fixed,
                              sumo_warnings=False)

    done = {'__all__': False}
    initial_states = testEnv.reset()
    mAgent['t'].state = initial_states
    s = mAgent['t'].state
    last_reward = 0
    while not done["__all__"]:
        a = mAgent['t'].maxAction(testEnv.encode(s['t'],'t'),3)
        #print(a)
        s, r, done, _ = testEnv.step({'t': a},last_reward)
        last_reward = r['t']
    testEnv.save_csv(out_csv, i)
    testEnv.close()