# phases = ['GGrrrrGGrrrr', 'rrGrrrrrGrrr', 'rrrGGrrrrGGr', 'rrrrrGrrrrrG', 'yyrrrryyrrrr', 'rryrrrrryrrr', 'rrryyrrrryyr', 'rrrrryrrrrry']

while not done['__all__']:
    i = 0
    print(step)
    for particle in swarm.population:

        env.start(particle.savedState)
        env.traffic_signals['t'].green_phase = phases.index(particle.env["phase"])
        env.traffic_signals['t'].time_since_last_phase_change = 20
        # env.traffic_signals = particle.env
        for agent_id in ql_agents.keys():
            ql_agents[agent_id].state = particle.encodedPos
            env.setRYGState(particle.env["phase"])

            env.traffic_signals['t'].next_action_time = particle.env["next_action_time"]
            # print("Particle ", i, " Sim step: ", env.traffic_signals['t'].env.sim_step,
            # "next_action_time: ", env.traffic_signals['t'].next_action_time,
            # "time_to_act: ", env.traffic_signals['t'].time_to_act,
            # "time since last phase change: ", env.traffic_signals['t'].time_since_last_phase_change)
            # env.getPhase()

            # print('Particle', i, 'performing action', particle.pos)
            # s, r, done, _ = env.step({"t": particle.pos})
            localSwarm = Swarm(2, args.min_green, args.max_green, savedFile, ql_agents[agent_id].state, env, maxAction)

            localBest = -1
            localBestReward = None
            for localParticle in localSwarm.population:
                for agent_id in ql_agents.keys():
                    ql_agents[agent_id].state = particle.encodedPos
                    env.setRYGState(particle.env["phase"])

                action = localParticle.pos.index(max(localParticle.pos))
                s, r, done, _ = env.stepLocal({"t": action})  # reward from previous particle is being used to calc r
                # ql_agents[agent_id].learn(next_state=env.encode(s[agent_id], agent_id), reward=r[agent_id])
                if localBestReward == None or r['t'] > localBestReward:
                    localBest = action
                    localBestReward = r['t']

                env.traffic_signals['t'].next_action_time = particle.env["next_action_time"]
                env.start(particle.savedState)
                env.traffic_signals['t'].green_phase = phases.index(particle.env["phase"])
                env.traffic_signals['t'].time_since_last_phase_change = 20

            inertiaW = 0.5 - ((0.5 - 0.1) / 1200) * env.sim_step
            # print(inertiaW)
            action = round(inertiaW * particle.pos.index(max(particle.pos)) + (1 - inertiaW) * localBest)
            particle.velocity[action] += 0.2
            s, r, done, _ = env.step({"t": action},
                                     particle.lastReward)  # reward from previous particle is being used to calc r
            print('Particle', i, 'performing action', action, "received a reward = ", r)
            # s, r, done, _ = env.step({"t": particle.pos})
            ql_agents[agent_id].learn(next_state=env.encode(s[agent_id], agent_id), reward=r[agent_id])
            particle.optimize(swarm, 0, 3, s['t'], r['t'], env.sim_step, maxAction)  # minVelocity, maxVelocity
            particle.encodedPos = env.encode(s[agent_id], agent_id)
        particle.savedState = env.save(i)
        particle.lastReward = r['t']
        # print("Particle ", i, " Sim step: ", env.traffic_signals['t'].env.sim_step, "next_action_time: ", env.traffic_signals['t'].next_action_time, "time_to_act: ", env.traffic_signals['t'].time_to_act)
        # env.getPhase()
        particle.env["phase"] = copy.deepcopy(env.getRYGState())
        particle.env["next_action_time"] = copy.deepcopy(env.traffic_signals['t'].next_action_time)
        particle.env["green_phase"] = env.traffic_signals['t'].green_phase
        # particle.env["time_since_last_phase_change"] = copy.deepcopy(env.traffic_signals['t'].time_since_last_phase_change) - 5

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

    if env.sim_step >= 5 and env.sim_step % 5 == 0:
        for particle in swarm.population:
            particle.resetPbest(maxAction)
        swarm.resetGbest(maxAction)

    # if env.sim_step >= 5 and env.sim_step % 5 == 0:

    flag = 1
    step += 1
output = '/Users/ashleyphan/PycharmProjects/psosumo/trainedAgents/big-intersection/qlpso/qlpso_' + experiment_time + '.pkl'
open(output, "x")
# os.makedirs(os.path.dirname(output))
with open(output, 'wb') as f:
    pickle.dump(ql_agents, f)
env.close()
out_csv = 'outputs/big-intersection/qlpso/testQLPSO_' + 'swarmsize' + str(swarmsize) + '_' + experiment_time
testEnv = SumoEnvironment(
    net_file=r'/Users/ashleyphan/PycharmProjects/psosumo/nets/big-intersection/big-intersection.net.xml',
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
    s, r, done, _ = testEnv.step({'t': ql_agents['t'].maxAction(testEnv.encode(s['t'], 't'), maxAction)}, last_reward)
    last_reward = r['t']
testEnv.save_csv(out_csv, run)
testEnv.close()