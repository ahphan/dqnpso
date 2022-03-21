import argparse
import os
import sys
import pickle
from datetime import datetime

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
    prs.add_argument("-route", dest="route", type=str, default=r'/Users/ashleyphan/PycharmProjects/psosumo/nets/2way-single-intersection/2000-2way.rou.xml', help="Route definition xml file.\n")
    prs.add_argument("-net", dest="net", type=str,
                     default=r'/Users/ashleyphan/PycharmProjects/psosumo/nets/triple-intersection/single3inter.net.xml',
                     help="Net definition xml file.\n")
    prs.add_argument("-a", dest="alpha", type=float, default=0.1, required=False, help="Alpha learning rate.\n")
    prs.add_argument("-g", dest="gamma", type=float, default=0.99, required=False, help="Gamma discount rate.\n")
    prs.add_argument("-e", dest="epsilon", type=float, default=0.05, required=False, help="Epsilon.\n")
    prs.add_argument("-me", dest="min_epsilon", type=float, default=0.005, required=False, help="Minimum epsilon.\n")
    prs.add_argument("-d", dest="decay", type=float, default=1.0, required=False, help="Epsilon decay.\n")
    prs.add_argument("-mingreen", dest="min_green", type=int, default=5, required=False, help="Minimum green time.\n")
    prs.add_argument("-maxgreen", dest="max_green", type=int, default=30, required=False, help="Maximum green time.\n")
    prs.add_argument("-gui", action="store_true", default=True, help="Run with visualization on SUMO.\n")
    prs.add_argument("-fixed", action="store_true", default=True, help="Run with fixed timing traffic signals.\n")
    prs.add_argument("-s", dest="seconds", type=int, default=2000, required=False, help="Number of simulation seconds.\n")
    prs.add_argument("-r", dest="reward", type=str, default='wait', required=False, help="Reward function: [-r queue] for average queue reward or [-r wait] for waiting time reward.\n")
    prs.add_argument("-runs", dest="runs", type=int, default=1, help="Number of runs.\n")
    args = prs.parse_args()
    experiment_time = datetime.now().strftime("%m%d%Y-%H%M%S")
    if (args.fixed):
        out_csv = '/Users/ashleyphan/PycharmProjects/psosumo/experiments/outputs/2way-single-intersection/fixedtest_' + experiment_time
    else:
        out_csv = '/Users/ashleyphan/PycharmProjects/psosumo/experiments/outputs/2way-single-intersection/qlearning/qlearningtest_' + experiment_time

    env = SumoEnvironment(net_file=args.net,
                          route_file=args.route,
                          out_csv_name=out_csv,
                          use_gui=args.gui,
                          num_seconds=args.seconds,
                          min_green=args.min_green,
                          max_green=args.max_green,
                          fixed_ts=args.fixed,
                          sumo_warnings=False)

    initial_states = env.reset()
    ql_agents = {ts: QLAgent(starting_state=env.encode(initial_states[ts], ts),
                             state_space=env.observation_space,
                             action_space=env.action_space,
                             alpha=args.alpha,
                             gamma=args.gamma,
                             exploration_strategy=EpsilonGreedy(initial_epsilon=args.epsilon,
                                                                min_epsilon=args.min_epsilon, decay=args.decay)) for ts
                 in env.ts_ids}

    for run in range(1, args.runs+1):
        done = {'__all__': False}
        infos = []
        last_reward = 0
        if args.fixed:
            while not done['__all__']:
                _, r, done, _ = env.step({},last_reward)
                last_reward = r
        else:
            last_reward = 0
            while not done['__all__']:
                actions = {ts: ql_agents[ts].act() for ts in ql_agents.keys()}

                s, r, done, _ = env.step(action=actions,lastReward= last_reward)

                last_reward = r['t']
                for agent_id in ql_agents.keys():
                    ql_agents[agent_id].learn(next_state=env.encode(s[agent_id], agent_id), reward=r[agent_id])
        # print("Completed run" + str(run))
        # initial_states = env.reset()
        # ql_agents['t'].state = env.encode(initial_states['t'],'t')

    if (args.fixed):
        env.save_csv(out_csv, run)
        env.close()
    else:
        output = '/Users/ashleyphan/PycharmProjects/psosumo/trainedAgents/2way-single-intersection/qlearning/qlearning' + str(args.seconds) + 'steps_' + experiment_time + '.pkl'
        open(output, "x")
        with open(output, 'wb') as f:
            pickle.dump(ql_agents, f)
        env.close()
        testEnv = SumoEnvironment(
            net_file=r'/Users/ashleyphan/PycharmProjects/psosumo/nets/2way-single-intersection/single-intersection.net.xml',
            route_file=args.route,
            out_csv_name=out_csv,
            use_gui=args.gui,
            num_seconds=args.seconds,
            min_green=args.min_green,
            max_green=args.max_green,
            fixed_ts=args.fixed,
            sumo_warnings=False)

        done = {'__all__': False}
        initial_states = testEnv.reset()
        ql_agents['t'].state = initial_states
        s = ql_agents['t'].state
        last_reward = 0
        while not done["__all__"]:
            action = {'t': ql_agents['t'].maxAction(testEnv.encode(s['t'], 't'),3)}
            s, r, done, _ = testEnv.step(action = action,lastReward= last_reward)
            last_reward = r['t']
        testEnv.save_csv(out_csv, run)
        testEnv.close()



