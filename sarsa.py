import numpy as np
from tqdm import tqdm

class Sarsa:

    def __init__(self, environment, agent, seed=6767, alpha=0.5, beta=1, gamma=0.8, epsilon=(0.2, 0.05)):
        self.rng = np.random.default_rng(seed)
        self.Q = self.rng.random((environment.rows, environment.cols, len(agent.actions)))
        self.E = np.zeros((environment.rows, environment.cols, len(agent.actions)))
        self.alpha, self.gamma, self.beta = alpha, gamma, beta
        self.epsilon_ends = epsilon
        self.epsilon = epsilon[0]
        self.environment, self.agent = environment, agent

    def greedy(self, r, c):
        return int(self.Q[r, c, :].argmax().item())

    def epsilon_greedy(self, r, c):
        random = self.rng.random(1).item()
        if random > self.epsilon:
            return self.greedy(r, c)
        else:
            return self.rng.integers(0, len(self.agent.actions))

    def train_episode(self):
        self.E = np.zeros((self.environment.rows, self.environment.cols, len(self.agent.actions)))
        self.agent.reset()
        action = self.epsilon_greedy(*self.agent.position)
        state = self.agent.position
        while not self.environment.is_done(*self.agent.position):
            reward = self.agent.take_action(action)
            next_action = self.epsilon_greedy(*self.agent.position)
            error = reward + self.gamma * self.Q[*self.agent.position, next_action] - self.Q[*state, action]
            self.E[*state, action] += 1
            for r in range(self.environment.rows):
                for c in range(self.environment.cols):
                    for a in range(len(self.agent.actions)):
                        self.Q[r, c, a] += self.alpha * error * self.E[r, c, a]
                        self.E[r, c, a] *= self.gamma * self.beta
            action = next_action
            state = self.agent.position

    def train_episodes(self, n):
        for episode in tqdm(range(n)):
            self.epsilon = max(self.epsilon_ends[1], self.epsilon_ends[0] - episode * (self.epsilon_ends[0] -
                                                                                       self.epsilon_ends[1]) / (
                    n - 1))
            self.train_episode()
