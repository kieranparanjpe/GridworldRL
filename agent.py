class Agent:

    def __init__(self, start_pos, environment):
        self.start_pos = start_pos
        self.position = start_pos
        self.actions = [(0, 1), (0, -1), (-1, 0), (1, 0)]
        self.environment = environment

    def reset(self):
        self.position = self.start_pos

    def take_action(self, action):
        move = self.actions[action]
        new_position = (self.position[0] + move[0], self.position[1] + move[1])
        if self.environment.valid_position(*new_position):
            self.position = new_position

        return self.environment.reward(*self.position)
