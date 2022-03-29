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
    prs.add_argument("-s", dest="seconds", type=int, default=100, required=False, help="Number of simulation seconds.\n")
    prs.add_argument("-r", dest="reward", type=str, default='wait', required=False, help="Reward function: [-r queue] for average queue reward or [-r wait] for waiting time reward.\n")
    prs.add_argument("-runs", dest="runs", type=int, default=1, help="Number of runs.\n")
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
    maxPos = [3, args.max_green]
    swarmsize = 2
    maxAction = 3
    totalSwarmSteps = 5
    path = r'C:\Users\ashle\PycharmProjects\dqnpso\experiments\maxqpso\q'
    for run in range(1, args.runs+1):
        initial_states = env.reset()
        mAgent = {ts: MAXQPSOAgent(starting_state=env.encode(initial_states[ts], ts),
                                 state_space=env.observation_space,
                                 action_space=env.action_space,
                                 alpha=args.alpha,
                                 gamma=args.gamma,
                                 ) for ts in env.ts_ids}

        phases = {}
        for j in range(len(env.traffic_signals)):
            phases[str(j)] = []
            for i in range(len(env.traffic_signals[str(j)].all_phases)):
                phases[str(j)].append(env.traffic_signals[str(j)].all_phases[i].state)

        for agent_id in env.ts_ids:
            mAgent[agent_id].action = {ts: random.randint(0,maxAction+1) for ts in mAgent.keys()}
            s, r, done, _ = env.step(action=mAgent[agent_id].action,lastReward = 0)
            for ts in env.ts_ids:
                mAgent[agent_id].rsum += r[ts]
                mAgent[agent_id].lastReward = r[ts]
                mAgent[agent_id].learnV(env.encode(s[ts],ts),r[ts],ts)
                mAgent[agent_id].V_copy = mAgent[agent_id].V.copy()
            mAgent[agent_id].next_action_time = copy.deepcopy(env.traffic_signals[agent_id].next_action_time)
            mAgent[agent_id].phase = copy.deepcopy(phases[ts][env.traffic_signals[agent_id].green_phase])
            mAgent[agent_id].phaseIndex = copy.deepcopy(env.traffic_signals[agent_id].green_phase)
        savedFile = env.save(path,-1)
        mAgent[agent_id].state = env.encode(s[agent_id], agent_id)
        mAgent[agent_id].savedState = savedFile




        done = {'__all__': False}
        infos = []
        flag = 0
        step = 0
    num = 0

    def MAXQPSO(mAgent, i, s, num, savedFile, lastReward):
        count = 0
        if mAgent.done:
            i = 7  # set to root
        mAgent.done = mAgent.done
        if mAgent.is_primitive(i):
            s, r, done, _ = env.step({"0": i}, lastReward)  # reward from previous particle is being used to calc r
            for ts in env.ts_ids:
                mAgent.rsum += r[ts]
                mAgent.learnV(env.encode(s[ts],ts),r[ts],ts)
                mAgent.V_copy = mAgent.V.copy()
                #mAgent.done = copy.deepcopy(done['__all__'])
            #mAgent.rsum += r
            #mAgent.V[i, s] = (1 - mAgent.alpha) * mAgent.V[i, s] + mAgent.alpha * r

            return [1, r['0'], s, done['__all__']]
        elif i <= mAgent.root:
            count = 0
            while not mAgent.is_terminal(i, mAgent.done):
                if (i == 4 or i == 5): # if action 4 or 5, then create particle swarm
                    for ts in env.ts_ids: # create swarm
                        swarm = localSwarm(swarmsize, args.min_green, args.max_green, savedFile, s, env, mAgent.graph[i], ts)
                        swarm.gbestPos = swarm.population[random.randint(0, swarmsize - 1)].pos
                    for step in range(0, totalSwarmSteps):
                        for particle in swarm.population:
                            env.start(particle.savedState)
                            env.traffic_signals['0'].next_action_time = particle.env['0']['next_action_time']
                            env.traffic_signals['0'].green_phase = phases['0'].index(particle.env['0']['phase'])
                            env.traffic_signals['0'].time_since_last_phase_change = 20
                        # env.traffic_signals = particle.env

                            mAgent.state = particle.encodedPos
                            env.setRYGState(particle.env['0']['phase'],'0')
                            gindex = particle.pos.index(max(particle.pos))
                            a = mAgent.graph[i][gindex]
                            #particle.velocity[a] += 0.2
                            #s, r, done, _ = env.step({"t": a}, particle.lastReward)
                            [N, r, s, savedFile] = MAXQPSO(mAgent, a, mAgent.state, num, savedFile, particle.lastReward)
                            mAgent.V_copy = mAgent.V.copy()
                            evaluate_res = mAgent.evaluate(i, mAgent.state) # why arent we doing anything with reward?
                            if not isinstance(s,tuple):
                                ss = env.encode(s['0'],'0')
                            else:
                                ss = s
                            if ss not in mAgent.C[i]:
                                mAgent.C[i][ss] = [0 for _ in range(mAgent.action_space+1)]
                            if (mAgent.C[i][ss][a] == -10):
                                mAgent.C[i][ss][a] = 0
                            mAgent.C[i][ss][a] = (1 - mAgent.alpha) * mAgent.C[i][ss][a] + mAgent.alpha * mAgent.gamma ** N * evaluate_res
                            count += N
                            particle.optimize(swarm, 0, 3, s, r, env.sim_step, mAgent.graph[i])  # minVelocity, maxVelocity
                            if not isinstance(s,tuple):
                                particle.encodedPos = env.encode(s['0'], '0')
                            else:
                                particle.encodedPos = s
                            particle.savedState = env.save(path,particle.ID)
                            particle.lastReward = r
                            particle.env["phase"] = copy.deepcopy(env.getRYGState('0'))
                            particle.env["next_action_time"] = copy.deepcopy(env.traffic_signals['0'].next_action_time)
                            particle.env["green_phase"] = env.traffic_signals['0'].green_phase
                        # particle.env["time_since_last_phase_change"] = copy.deepcopy(env.traffic_signals['0'].time_since_last_phase_change) - 5
                        # force end loop
                        # particle.env = env.traffic_signals
                        # print('sim time =', particle.env['0'].sim_step)
                        #c += 1

                        if (env.sim_step % 5) == 0:
                            p = 0
                            print('gBest = ', swarm.gbestPos.index(max(swarm.gbestPos)), 'f(gBest) = ', swarm.gbestReward)
                            for particle in swarm.population:
                                print('Particle ', p, 'pBest = ', particle.bestPos.index(max(particle.bestPos)), 'f(pBest) = ',
                                          particle.bestReward)
                                p += 1
                    return [count, r, s, savedFile]
                else: # i == 6
                    for x in range(0,2):
                        env.start(mAgent.savedState)
                        gindex = x
                        a = mAgent.graph[i][gindex]
                        oldS = mAgent.state[:]
                        [N, r, s, doneAll] = MAXQPSO(mAgent, a, mAgent.state, num, mAgent.savedState, mAgent.lastReward)
                        mAgent.V_copy = mAgent.V.copy()
                        evaluate_res = mAgent.evaluate(i, oldS)
                        #ss = env.encode(s['0'], '0')
                        ss = oldS[:]
                        if ss not in mAgent.C[i]:
                            mAgent.C[i][ss] = [0 for _ in range(mAgent.action_space+1)]
                        mAgent.C[i][ss][a] = (1 - mAgent.alpha) * mAgent.C[i][ss][
                            a] + mAgent.alpha * mAgent.gamma ** N * evaluate_res

                    mAgent.state = ss[:]
                    for step in range(0,3):
                        env.start(mAgent.savedState)
                        env.traffic_signals['0'].next_action_time = mAgent.next_action_time
                        env.traffic_signals['0'].green_phase = mAgent.phaseIndex
                        env.traffic_signals['0'].time_since_last_phase_change = 20
                        # env.traffic_signals = particle.env

                        env.setRYGState(mAgent.phase, '0')
                        #gindex = random.randint(0, len(mAgent.graph[i]) -1)
                        gindex = 0
                        if mAgent.V[mAgent.state][1] > mAgent.V[mAgent.state][gindex]:
                            gindex = 1
                        a = mAgent.graph[i][gindex]
                        a2 = mAgent.greed_act(a,mAgent.state)
                        [N, r, s, doneAll] = MAXQPSO(mAgent, a2, mAgent.state, num, savedFile, mAgent.lastReward)
                        mAgent.lastReward = copy.deepcopy(r)
                        mAgent.rsum += r
                        mAgent.done = copy.deepcopy(doneAll)
                        if not isinstance(s,tuple):
                            mAgent.state = env.encode(s['0'],'0')
                        else:
                            mAgent.state = s
                        mAgent.savedState = env.save(path,-1)
                        mAgent.next_action_time = copy.deepcopy(env.traffic_signals['0'].next_action_time)
                        mAgent.phase = copy.deepcopy(phases[env.traffic_signals['0'].green_phase])
                        mAgent.phaseIndex = copy.deepcopy(env.traffic_signals['0'].green_phase)

                        count += N
                    # if env.sim_step >= 5 and env.sim_step % 5 == 0:
                #     for particle in swarm.population:
                #         particle.resetPbest(maxAction)
                #     swarm.resetGbest(maxAction)

                # if env.sim_step >= 5 and env.sim_step % 5 == 0:

                flag = 1
                print('The count is ',count)
                print('is done? ', mAgent.done)
                if count >= 1000:
                    return [count,r,s, None]
            count += N
        return [count, mAgent.rsum, mAgent.state, mAgent.lastReward]

for agent_id in mAgent.keys():
    MAXQPSO(mAgent[agent_id],6, mAgent[agent_id].state, num, savedFile, lastReward=None)

output = '/Users/ashleyphan/PycharmProjects/psosumo/trainedAgents/2way-single-intersection/maxqpso/maxqpso_' + experiment_time + '.pkl'
open(output, "x")
with open(output, 'wb') as f:
    pickle.dump(mAgent, f)
env.close()
out_csv = 'outputs/2way-single-intersection/maxqpso/testMAXQPSO_' + 'swarmsize' + str(swarmsize) + '_' + experiment_time
testEnv = SumoEnvironment(net_file=r'/Users/ashleyphan/PycharmProjects/psosumo/nets/2way-single-intersection/single-intersection.net.xml',
                          route_file=args.route,
                          out_csv_name=out_csv,
                          use_gui=args.gui,
                          num_seconds=2000,
                          min_green=args.min_green,
                          max_green=args.max_green,
                          fixed_ts=args.fixed,
                          sumo_warnings=False)

done = {'__all__': False}
initial_states = testEnv.reset()
mAgent['0'].state = initial_states
s = mAgent['0'].state
last_reward = 0
while not done["__all__"]:
    a = mAgent['0'].maxAction(testEnv.encode(s['0'],'0'),3)
    print(a)
    s, r, done, _ = testEnv.step({'0': a},last_reward)
    last_reward = r['0']
testEnv.save_csv(out_csv, run)
testEnv.close()