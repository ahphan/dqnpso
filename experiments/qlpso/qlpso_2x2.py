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
                     default=r'C:\Users\ashle\PycharmProjects\dqnpso\nets\triple-intersection\2interconv.rou.xml',
                     help="Route definition xml file.\n")
    prs.add_argument("-net", dest="net", type=str,
                     default=r'C:\Users\ashle\PycharmProjects\dqnpso\nets\triple-intersection\2intersection.net.xml',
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
    prs.add_argument("-s", dest="seconds", type=int, default=1800, required=False, help="Number of simulation seconds.\n")
    prs.add_argument("-r", dest="reward", type=str, default='wait', required=False, help="Reward function: [-r queue] for average queue reward or [-r wait] for waiting time reward.\n")
    prs.add_argument("-runs", dest="runs", type=int, default=5, help="Number of runs.\n")
    args = prs.parse_args()
    experiment_time = datetime.now().strftime("%m%d%Y-%H%M%S")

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
    maxAction = 3
    initial_states = env.reset()
    ql_agents = {ts: QLPSOAgent(starting_state=env.encode(initial_states[ts], ts),
                                state_space=env.observation_space,
                                action_space=env.action_space,
                                alpha=args.alpha,
                                gamma=args.gamma,
                                exploration_strategy=EpsilonGreedy(initial_epsilon=args.epsilon,
                                                                   min_epsilon=args.min_epsilon, decay=args.decay)) for
                 ts in env.ts_ids}

    path = r'C:\Users\ashle\PycharmProjects\dqnpso\experiments\maxqpso\x'
    for run in range(1, args.runs+1):

        for agent_id in ql_agents.keys():
            # ql_agents[agent_id].prevState = particle.encodedPos
            actions = {ts: ql_agents[ts].act() for ts in ql_agents.keys()}
            s, r, done, _ = env.step(action=actions,lastReward = 0)
            ql_agents[agent_id].learn(next_state=env.encode(s[agent_id], agent_id), reward=r[agent_id])

        savedFile = env.save(path,-1)
        curState = {agent_id: env.encode(s[agent_id], agent_id) for agent_id in ql_agents.keys()}
        swarm = {agent_id: Swarm(swarmsize, args.min_green, args.max_green, savedFile, curState[agent_id], env, maxAction, agent_id) for agent_id in ql_agents.keys()}
        for agent_id in ql_agents.keys():
            swarm[agent_id].gbestPos = swarm[agent_id].population[random.randint(0, swarmsize-1)].pos

        phases = {}
        for j in range(len(env.traffic_signals)):
            phases[str(j)] = []
            for i in range(len(env.traffic_signals[str(j)].all_phases)):
                phases[str(j)].append(env.traffic_signals[str(j)].all_phases[i].state)
        done = {'__all__': False}
        infos = []
        flag = 0
        step = 0

        #phases = ['GGrrrrGGrrrr', 'rrGrrrrrGrrr', 'rrrGGrrrrGGr', 'rrrrrGrrrrrG', 'yyrrrryyrrrr', 'rryrrrrryrrr', 'rrryyrrrryyr', 'rrrrryrrrrry']

        while not done['__all__']:
            i = 0
            #print(step)
            for ts in env.ts_ids:
                for particle in swarm[ts].population:

                    env.start(particle.savedState)
                    env.traffic_signals[ts].green_phase = phases[ts].index(particle.env["phase"])
                    env.traffic_signals[ts].time_since_last_phase_change = 20
                    for agent_id in ql_agents.keys():
                        ql_agents[agent_id].state = particle.encodedPos
                        env.setRYGState(particle.env["phase"],ts)

                        env.traffic_signals[ts].next_action_time = particle.env["next_action_time"]
                        #print("Particle ", i, " Sim step: ", env.traffic_signals['t'].env.sim_step,
                              #"next_action_time: ", env.traffic_signals['t'].next_action_time,
                              #"time_to_act: ", env.traffic_signals['t'].time_to_act,
                              #"time since last phase change: ", env.traffic_signals['t'].time_since_last_phase_change)
                        #env.getPhase()

                        # print('Particle', i, 'performing action', particle.pos)
                        # s, r, done, _ = env.step({"t": particle.pos})
                        localSwarm = Swarm(2, args.min_green, args.max_green, savedFile, ql_agents[agent_id].state, env, maxAction, ts)

                        localBest = -1
                        localBestReward = None
                        for localParticle in localSwarm.population:
                            for agent_id in ql_agents.keys():
                                ql_agents[agent_id].state = particle.encodedPos
                                env.setRYGState(particle.env["phase"],agent_id)
                                env.traffic_signals[agent_id].time_since_last_phase_change = 20
                            action = {ts: localParticle.pos.index(max(localParticle.pos)) for ts in env.ts_ids}
                            #s, r, done, _ = env.stepLocal({"t": action})  # reward from previous particle is being used to calc r
                            s, r, done, _ = env.stepLocal(action)
                            #ql_agents[agent_id].learn(next_state=env.encode(s[agent_id], agent_id), reward=r[agent_id])
                            for rs in env.ts_ids:
                                if localBestReward == None or r[rs] > localBestReward:
                                    localBest = action
                                    localBestReward = r[rs]

                            env.traffic_signals[agent_id].next_action_time = particle.env["next_action_time"]
                            env.start(particle.savedState)
                            env.traffic_signals[agent_id].green_phase = phases[ts].index(particle.env["phase"])
                            env.traffic_signals[agent_id].time_since_last_phase_change = 20

                        inertiaW = 0.5 - ((0.5 - 0.1) / 1200) * env.sim_step
                        #print(inertiaW)
                        actions = {ts: round(inertiaW * particle.pos.index(max(particle.pos)) + (1-inertiaW) * localBest[agent_id]) for ts in ql_agents.keys()}
                        for action in actions:
                            particle.velocity[int(actions[action])] += 0.2
                        s, r, done, _ = env.step(actions, particle.lastReward) # reward from previous particle is being used to calc r
                        #print('Particle', i, 'performing action', action, "received a reward = ", r)
                        #s, r, done, _ = env.step({"t": particle.pos})
                        ql_agents[agent_id].learn(next_state=env.encode(s[agent_id], agent_id), reward=r[agent_id])
                        particle.optimize(swarm[agent_id], 0, 1, s[agent_id], r[agent_id], env.sim_step, maxAction) #minVelocity, maxVelocity
                        particle.encodedPos = env.encode(s[agent_id], agent_id)
                    particle.savedState = env.save(path,i)
                    particle.lastReward = r[ts]
                    #print("Particle ", i, " Sim step: ", env.traffic_signals['t'].env.sim_step, "next_action_time: ", env.traffic_signals['t'].next_action_time, "time_to_act: ", env.traffic_signals['t'].time_to_act)
                    #env.getPhase()
                    particle.env["phase"] = copy.deepcopy(env.getRYGState(ts))
                    particle.env["next_action_time"] = copy.deepcopy(env.traffic_signals[ts].next_action_time)
                    particle.env["green_phase"] = env.traffic_signals[ts].green_phase
                    #particle.env["time_since_last_phase_change"] = copy.deepcopy(env.traffic_signals['t'].time_since_last_phase_change) - 5

                    #particle.env = env.traffic_signals
                    #print('sim time =', particle.env['t'].sim_step)
                    i += 1

            if (env.sim_step % 5) == 0:
                p = 0
                #print('gBest = ', swarm.gbestPos.index(max(swarm.gbestPos)), 'f(gBest) = ', swarm.gbestReward)
                for ts in env.ts_ids:
                    for particle in swarm[ts].population:
                        #print('Particle ', p, 'pBest = ', particle.bestPos.index(max(particle.bestPos)), 'f(pBest) = ', particle.bestReward)
                        p += 1

                    for particle in swarm[ts].population:
                        particle.resetPbest(maxAction)
                    swarm[ts].resetGbest(maxAction)

            # if env.sim_step >= 5 and env.sim_step % 5 == 0:
            #     for particle in swarm.population:
            #         particle.resetPbest(maxAction)
            #     swarm.resetGbest(maxAction)

            # if env.sim_step >= 5 and env.sim_step % 5 == 0:


            flag = 1
            step += 1
        print("Done with episode ",run)
        initialStates = env.reset()
        for ts in env.ts_ids:
            ql_agents[ts].state = env.encode(initialStates[ts],ts)

    output = r'C:\Users\ashle\PycharmProjects\dqnpso\trainedAgents\3-intersection\qlpso\qlpso_' + experiment_time + '.pkl'
    open(output, "x")
    # os.makedirs(os.path.dirname(output))
    with open(output, 'wb') as f:
        pickle.dump(ql_agents, f)
    env.close()
    out_csv = r'C:\Users\ashle\PycharmProjects\dqnpso\experiments\outputs\3-intersection\qlpso\5eps-2-inter-QLPSO_' + 'swarmsize' + str(
        swarmsize) + '_' + experiment_time
    testEnv = SumoEnvironment(net_file=args.net,
                              route_file=args.route,
                              out_csv_name=out_csv,
                              use_gui=args.gui,
                              num_seconds=1800,
                              min_green=args.min_green,
                              max_green=args.max_green,
                              fixed_ts=args.fixed,
                              sumo_warnings=False)

    done = {'__all__': False}
    count = [0, 0]
    initial_states = testEnv.reset()
    for agent_id in ql_agents.keys():
        ql_agents[agent_id].state = initial_states[agent_id]
        s[agent_id] = ql_agents[agent_id].state
    last_reward = 0
    while not done["__all__"]:
        # action = abs(ql_agents['t'].maxAction(testEnv.encode(s['t'], 't'),1))

        actions = {ts: ql_agents[ts].maxAction(testEnv.encode(s[ts], ts), maxAction, count) for ts in ql_agents.keys()}
        for agent_id in ql_agents.keys():
            actions[agent_id] = abs(actions[agent_id])
            testEnv.traffic_signals[agent_id].time_since_last_phase_change = 20
        s, r, done, _ = testEnv.step(action=actions, lastReward=last_reward)
        last_reward = sum(r[ts] for ts in env.ts_ids)  # has two rewards, '1' and '2'
    print("random = ", count[0], "not random = ", count[1])
    testEnv.save_csv(out_csv, run)
    testEnv.close()


