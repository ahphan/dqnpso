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
                     default=r'C:\Users\ashle\PycharmProjects\dqnpso\nets\triple-intersection\single3interconv.rou.xml',
                     help="Route definition xml file.\n")
    prs.add_argument("-net", dest="net", type=str,
                     default=r'C:\Users\ashle\PycharmProjects\dqnpso\nets\triple-intersection\single3inter.net.xml',
                     help="Net definition xml file.\n")
    prs.add_argument("-a", dest="alpha", type=float, default=0.1, required=False, help="Alpha learning rate.\n")
    prs.add_argument("-g", dest="gamma", type=float, default=0.99, required=False, help="Gamma discount rate.\n")
    prs.add_argument("-e", dest="epsilon", type=float, default=0.05, required=False, help="Epsilon.\n")
    prs.add_argument("-me", dest="min_epsilon", type=float, default=0.005, required=False, help="Minimum epsilon.\n")
    prs.add_argument("-d", dest="decay", type=float, default=1.0, required=False, help="Epsilon decay.\n")
    prs.add_argument("-mingreen", dest="min_green", type=int, default=10, required=False, help="Minimum green time.\n")
    prs.add_argument("-maxgreen", dest="max_green", type=int, default=30, required=False, help="Maximum green time.\n")
    prs.add_argument("-gui", action="store_true", default=True, help="Run with visualization on SUMO.\n")
    prs.add_argument("-fixed", action="store_true", default=False, help="Run with fixed timing traffic signals.\n")
    prs.add_argument("-s", dest="seconds", type=int, default=1000, required=False, help="Number of simulation seconds.\n")
    prs.add_argument("-r", dest="reward", type=str, default='wait', required=False, help="Reward function: [-r queue] for average queue reward or [-r wait] for waiting time reward.\n")
    prs.add_argument("-runs", dest="runs", type=int, default=1, help="Number of runs.\n")
    args = prs.parse_args()
    experiment_time = datetime.now().strftime("%m%d%Y-%H%M%S")

    maxAct = 3
    env = SumoEnvironment(net_file=args.net,
                          route_file=args.route,
                          #out_csv_name=out_csv,
                          use_gui=args.gui,
                          num_seconds=args.seconds,
                          min_green=args.min_green,
                          max_green=args.max_green,
                          fixed_ts=args.fixed,
                          sumo_warnings=False)

    minPos = [0, args.min_green]
    maxPos = [1, args.max_green]
    swarmsize = 2
    maxAction = maxAct
    for run in range(1, args.runs+1):
        initial_states = env.reset()
        ql_agents = {ts: QLPSOAgent(starting_state=env.encode(initial_states[ts], ts),
                                 state_space=env.observation_space,
                                 action_space=env.action_space,
                                 alpha=args.alpha,
                                 gamma=args.gamma,
                                 exploration_strategy=EpsilonGreedy(initial_epsilon=args.epsilon, min_epsilon=args.min_epsilon, decay=args.decay)) for ts in env.ts_ids}


        for agent_id in ql_agents.keys():
            # ql_agents[agent_id].prevState = particle.encodedPos
            actions = {ts: ql_agents[ts].act() for ts in ql_agents.keys()}
            s, r, done, _ = env.step(action=actions,lastReward = 0)
            ql_agents[agent_id].learn(next_state=env.encode(s[agent_id], agent_id), reward=r[agent_id])
        path = r'C:\Users\ashle\PycharmProjects\dqnpso\experiments\maxqpso\m'
        savedFile = env.save(path,-1)
        curState = {agent_id: env.encode(s[agent_id], agent_id) for agent_id in ql_agents.keys()}
        for agent_id in ql_agents.keys():
            swarm = Swarm(swarmsize, args.min_green, args.max_green, savedFile, curState[agent_id], env, maxAction, agent_id)
            swarm.gbestPos = swarm.population[random.randint(0, swarmsize-1)].pos

        phases = []
        for i in range(len(env.traffic_signals['0'].all_phases)):
            phases.append(env.traffic_signals['0'].all_phases[i].state)
        done = {'__all__': False}
        infos = []
        flag = 0
        step = 0

        #phases = ['GGrrrrGGrrrr', 'rrGrrrrrGrrr', 'rrrGGrrrrGGr', 'rrrrrGrrrrrG', 'yyrrrryyrrrr', 'rryrrrrryrrr', 'rrryyrrrryyr', 'rrrrryrrrrry']

        while not done['__all__']:
            i = 0
            print(step)
            for particle in swarm.population:

                env.start(particle.savedState)
                env.traffic_signals['0'].green_phase = phases.index(particle.env["phase"])
                env.traffic_signals['0'].time_since_last_phase_change = 20
                #env.traffic_signals = particle.env
                for agent_id in ql_agents.keys():
                    ql_agents[agent_id].state = particle.encodedPos
                    env.setRYGState(particle.env["phase"],'0')

                    env.traffic_signals['0'].next_action_time = particle.env["next_action_time"]
                    #print("Particle ", i, " Sim step: ", env.traffic_signals['0'].env.sim_step,
                          #"next_action_time: ", env.traffic_signals['0'].next_action_time,
                          #"time_to_act: ", env.traffic_signals['0'].time_to_act,
                          #"time since last phase change: ", env.traffic_signals['0'].time_since_last_phase_change)
                    #env.getPhase()

                    # print('Particle', i, 'performing action', particle.pos)
                    # s, r, done, _ = env.step({"t": particle.pos})
                    localSwarm = Swarm(2, args.min_green, args.max_green, savedFile, ql_agents[agent_id].state, env, maxAction, '0')

                    localBest = -1
                    localBestReward = None
                    for localParticle in localSwarm.population:
                        for agent_id in ql_agents.keys():
                            ql_agents[agent_id].state = particle.encodedPos
                            env.setRYGState(particle.env["phase"],'0')

                        action = localParticle.pos.index(max(localParticle.pos))
                        s, r, done, _ = env.stepLocal({"0": action})  # reward from previous particle is being used to calc r
                        #ql_agents[agent_id].learn(next_state=env.encode(s[agent_id], agent_id), reward=r[agent_id])
                        if localBestReward == None or r['0'] > localBestReward:
                            localBest = action
                            localBestReward = r['0']

                        env.traffic_signals['0'].next_action_time = particle.env["next_action_time"]
                        env.start(particle.savedState)
                        env.traffic_signals['0'].green_phase = phases.index(particle.env["phase"])
                        env.traffic_signals['0'].time_since_last_phase_change = 20

                    inertiaW = 0.5 - ((0.5 - 0.1) / 1200) * env.sim_step
                    print(inertiaW)
                    action = round(inertiaW * particle.pos.index(max(particle.pos)) + (1-inertiaW) * localBest)
                    particle.velocity[action] += 0.2
                    s, r, done, _ = env.step({0: action}, particle.lastReward) # reward from previous particle is being used to calc r
                    print('Particle', i, 'performing action', action, "received a reward = ", r)
                    #s, r, done, _ = env.step({"t": particle.pos})
                    ql_agents[agent_id].learn(next_state=env.encode(s[agent_id], agent_id), reward=r[agent_id])
                    particle.optimize(swarm, 0, 1, s['0'], r['0'], env.sim_step, maxAction) #minVelocity, maxVelocity
                    particle.encodedPos = env.encode(s[agent_id], agent_id)
                particle.savedState = env.save(path,i)
                particle.lastReward = r['0']
                #print("Particle ", i, " Sim step: ", env.traffic_signals['0'].env.sim_step, "next_action_time: ", env.traffic_signals['0'].next_action_time, "time_to_act: ", env.traffic_signals['0'].time_to_act)
                #env.getPhase()
                particle.env["phase"] = copy.deepcopy(env.getRYGState())
                particle.env["next_action_time"] = copy.deepcopy(env.traffic_signals['0'].next_action_time)
                particle.env["green_phase"] = env.traffic_signals['0'].green_phase
                #particle.env["time_since_last_phase_change"] = copy.deepcopy(env.traffic_signals['0'].time_since_last_phase_change) - 5

                #particle.env = env.traffic_signals
                #print('sim time =', particle.env['0'].sim_step)
                i += 1

            if (env.sim_step % 5) == 0:
                p = 0
                print('gBest = ', swarm.gbestPos.index(max(swarm.gbestPos)), 'f(gBest) = ', swarm.gbestReward)
                for particle in swarm.population:
                    print('Particle ', p, 'pBest = ', particle.bestPos.index(max(particle.bestPos)), 'f(pBest) = ', particle.bestReward)
                    p += 1

            if env.sim_step >= 5 and env.sim_step % 5 == 0:
                for particle in swarm.population:
                    particle.resetPbest(maxAction)
                swarm.resetGbest(maxAction)

            # if env.sim_step >= 5 and env.sim_step % 5 == 0:


            flag = 1
            step += 1
        output = r'C:\Users\ashle\PycharmProjects\dqnpso\experiments\outputs\3-intersection\qlpso\qlpso_' + experiment_time + '.pkl'
        open(output, "x")
        #os.makedirs(os.path.dirname(output))
        with open(output, 'wb') as f:
            pickle.dump(ql_agents, f)
        env.close()
        out_csv = r'C:\Users\ashle\PycharmProjects\dqnpso\experiments\outputs\3-intersection\qlpso\testQLPSO_' + 'swarmsize' + str(swarmsize) + '_' + experiment_time
        testEnv = SumoEnvironment(net_file=args.net,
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
        ql_agents['0'].state = initial_states
        s = ql_agents['0'].state
        last_reward = 0
        while not done["__all__"]:
            s, r, done, _ = testEnv.step({'0':ql_agents['0'].maxAction(testEnv.encode(s['0'],'0'),maxAct)},last_reward)
            last_reward = r['0']
        testEnv.save_csv(out_csv, run)
        testEnv.close()


