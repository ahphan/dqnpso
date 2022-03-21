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
from sumo_rl.agents.qlpso_agent import Swarm
from sumo_rl.agents.qlpso_agent import QLPSOAgent
import copy

if __name__ == '__main__':

    prs = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter,
                                  description="""Q-Learning Single-Intersection""")
    prs.add_argument("-route", dest="route", type=str,
                     default=r'/Users/ashleyphan/PycharmProjects/psosumo/nets/2way-single-intersection/1000timestep.rou.xml',
                     help="Route definition xml file.\n")
    prs.add_argument("-a", dest="alpha", type=float, default=0.1, required=False, help="Alpha learning rate.\n")
    prs.add_argument("-g", dest="gamma", type=float, default=0.99, required=False, help="Gamma discount rate.\n")
    prs.add_argument("-e", dest="epsilon", type=float, default=0.05, required=False, help="Epsilon.\n")
    prs.add_argument("-me", dest="min_epsilon", type=float, default=0.005, required=False, help="Minimum epsilon.\n")
    prs.add_argument("-d", dest="decay", type=float, default=1.0, required=False, help="Epsilon decay.\n")
    prs.add_argument("-mingreen", dest="min_green", type=int, default=10, required=False, help="Minimum green time.\n")
    prs.add_argument("-maxgreen", dest="max_green", type=int, default=30, required=False, help="Maximum green time.\n")
    prs.add_argument("-gui", action="store_true", default=True, help="Run with visualization on SUMO.\n")
    prs.add_argument("-fixed", action="store_true", default=False, help="Run with fixed timing traffic signals.\n")
    prs.add_argument("-s", dest="seconds", type=int, default=1200, required=False,
                     help="Number of simulation seconds.\n")
    prs.add_argument("-r", dest="reward", type=str, default='wait', required=False,
                     help="Reward function: [-r queue] for average queue reward or [-r wait] for waiting time reward.\n")
    prs.add_argument("-runs", dest="runs", type=int, default=1, help="Number of runs.\n")
    args = prs.parse_args()
    experiment_time = datetime.now().strftime("%m%d%Y-%H%M%S")

    env = SumoEnvironment(
        net_file=r'/nets/2way-single-intersection/single-intersection.net.xml',
        route_file=args.route,
        # out_csv_name=out_csv,
        use_gui=args.gui,
        num_seconds=args.seconds,
        min_green=args.min_green,
        max_green=args.max_green,
        fixed_ts=args.fixed,
        sumo_warnings=False)

    env2 = SumoEnvironment(
        net_file=r'/nets/2way-single-intersection/single-intersection.net.xml',
        route_file=args.route,
        # out_csv_name=out_csv,
        use_gui=args.gui,
        num_seconds=args.seconds,
        min_green=args.min_green,
        max_green=args.max_green,
        fixed_ts=args.fixed,
        sumo_warnings=False)

    env3 = SumoEnvironment(
        net_file=r'/nets/2way-single-intersection/single-intersection.net.xml',
        route_file=args.route,
        # out_csv_name=out_csv,
        use_gui=args.gui,
        num_seconds=args.seconds,
        min_green=args.min_green,
        max_green=args.max_green,
        fixed_ts=args.fixed,
        sumo_warnings=False)

    totalEnvs = [env, env2, env3]
    minPos = [0, args.min_green]
    maxPos = [3, args.max_green]
    swarmsize = 3
    for run in range(1, args.runs + 1):
        initial_states = totalEnvs[0].reset()
        ql_agents = {ts: QLPSOAgent(starting_state=env.encode(initial_states[ts], ts),
                                    state_space=env.observation_space,
                                    action_space=env.action_space,
                                    alpha=args.alpha,
                                    gamma=args.gamma,
                                    exploration_strategy=EpsilonGreedy(initial_epsilon=args.epsilon,
                                                                       min_epsilon=args.min_epsilon, decay=args.decay))
                     for ts in env.ts_ids}

        curState = []
        for i in range(len(totalEnvs)):
            totalEnvs[i].reset()
            for agent_id in ql_agents.keys():
                # ql_agents[agent_id].prevState = particle.encodedPos
                actions = {ts: ql_agents[ts].act() for ts in ql_agents.keys()}
                s, r, done, _ = totalEnvs[i].step(action=actions)
                ql_agents[agent_id].learn(next_state=totalEnvs[i].encode(s[agent_id], agent_id), reward=r[agent_id])

            savedFile = env.save(-1)
            curState.append(totalEnvs[i].encode(s['t'], 't'))
        swarm = Swarm(swarmsize, args.min_green, args.max_green, savedFile, curState, totalEnvs)
        swarm.gbestPos = swarm.population[random.randint(0, swarmsize - 1)].pos

        done = {'__all__': False}
        infos = []
        flag = 0
        step = 0
        while not done['__all__']:
            i = 0
            print(step)
            for particle in swarm.population:
                totalEnvs[i].start(particle.savedState)
                print(totalEnvs[i].CONNECTION_LABEL, "Green Phase: ", totalEnvs[i].traffic_signals['t'].green_phase, "Next action time: ", totalEnvs[i].traffic_signals['t'].next_action_time)
                # env.traffic_signals = particle.env
                for agent_id in ql_agents.keys():
                    ql_agents[agent_id].state = particle.encodedPos
                    # print('Particle', i, 'performing action', particle.pos)
                    # s, r, done, _ = env.step({"t": particle.pos})
                    action = particle.pos.index(max(particle.pos))
                    print('Particle', i, 'performing action', action)
                    s, r, done, _ = totalEnvs[i].step({"t": action})
                    # s, r, done, _ = env.step({"t": particle.pos})
                    ql_agents[agent_id].learn(next_state=totalEnvs[i].encode(s[agent_id], agent_id), reward=r[agent_id])
                    particle.optimize(swarm, 0, 3, s['t'], r['t'], totalEnvs[i].sim_step)  # minVelocity, maxVelocity
                    particle.encodedPos = totalEnvs[i].encode(s[agent_id], agent_id)
                particle.savedState = totalEnvs[i].save(i)
                #totalEnvs[i].close()
                # particle.env = env.traffic_signals
                # print('sim time =', particle.env['t'].sim_step)
                i += 1

            if (env.sim_step % 5) == 0:
                p = 0
                print('gBest = ', swarm.gbestPos.index(max(swarm.gbestPos)), 'f(gBest) = ', swarm.gbestReward)
                for particle in swarm.population:
                    print('Particle ', p, 'pBest = ', particle.bestPos.index(max(particle.bestPos)), 'f(pBest) = ',
                          particle.bestReward)
                    p += 1

            flag = 1
            step += 1
        output = '/Users/ashleyphan/PycharmProjects/psosumo/trainedAgents/2way-single-intersection/qlpso/qlpso_' + experiment_time + '.pkl'
        open(output, "x")
        # os.makedirs(os.path.dirname(output))
        with open(output, 'wb') as f:
            pickle.dump(ql_agents, f)
        env.close()
        out_csv = 'outputs/2way-single-intersection/qlpso/testQLPSO_' + 'swarmsize' + str(
            swarmsize) + '_' + experiment_time
        testEnv = SumoEnvironment(
            net_file=r'/nets/2way-single-intersection/single-intersection.net.xml',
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
        while not done["__all__"]:
            s, r, done, _ = testEnv.step({'t': ql_agents['t'].maxAction(testEnv.encode(s['t'], 't'))})
        testEnv.save_csv(out_csv, run)
        testEnv.close()


