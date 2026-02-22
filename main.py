from environment import Environment, render_world
from sarsa import Sarsa
from agent import Agent

def main():
    environment = Environment((9, 9), (6, 7), array=
    [
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, 0, 1, 0, 0, 0, 1],
        [0, 0, 0, 1, 0, 0, 0, 1, 0],
        [0, 0, 1, 0, 0, 0, 1, 2, 0],
        [0, 0, 0, 1, 1, 0, 1, 1, 0],
        [0, 0, 0, 1, 0, 0, 0, 0, 0],
    ]
                              )
    agent = Agent((1, 1), environment)

    sarsa = Sarsa(environment, agent,
                  alpha=0.1,
                  beta=0.9,
                  gamma=0.9,
                  epsilon=(0.2, 0.05))

    render_world(environment, agent)
    sarsa.train_episodes(1000)
    render_world(environment, agent, sarsa.Q)

    agent.reset()
    render_world(environment, agent)

    while not environment.is_done(*agent.position):
        agent.take_action(sarsa.greedy(*agent.position))
        render_world(environment, agent)


if __name__ == "__main__":
    main()