import numpy as np
import pygame

class Environment:

    def __init__(self, dimension, destination, array=[]):
        if len(array) == 0:
            self.array = np.zeros(dimension)
        else:
            self.array = np.array(array)
        self.rows, self.cols = self.array.shape[0], self.array.shape[1]
        self.array[destination[0], destination[1]] = 2

    def valid_position(self, r, c):
        if r < 0 or c < 0 or r >= self.rows or c >= self.cols or self.array[r, c] == 1:
            return False
        return True

    def reward(self, r, c):
        if self.array[r, c] == 2:
            return 0
        return -1

    def is_done(self, r, c):
        return self.array[r, c] == 2

def _draw_arrow(screen, center_x, center_y, direction, length=12, color=(0, 0, 0), width=2):
    dr, dc = direction
    if dr == 0 and dc == 0:
        return
    start = (center_x, center_y)
    end = (int(center_x + dc * length), int(center_y + dr * length))
    pygame.draw.line(screen, color, start, end, width)
    # Arrowhead
    back = (int(end[0] - dc * 4), int(end[1] - dr * 4))
    left = (int(back[0] - dr * 3), int(back[1] + dc * 3))
    right = (int(back[0] + dr * 3), int(back[1] - dc * 3))
    pygame.draw.polygon(screen, color, [end, left, right])


def render_world(env, agent, Q=None):
    pygame.init()
    size = 400
    screen = pygame.display.set_mode((size, size))
    pygame.display.set_caption("Gridworld")

    rows, cols = env.array.shape
    cell_w = size / cols
    cell_h = size / rows

    screen.fill((255, 255, 255))

    for r in range(rows):
        for c in range(cols):
            x = int(c * cell_w)
            y = int(r * cell_h)
            w = int(cell_w)
            h = int(cell_h)

            if env.array[r, c] == 1:
                color = (0, 0, 0)
            elif env.array[r, c] == 2:
                color = (0, 0, 255)
            else:
                color = (255, 255, 255)

            pygame.draw.rect(screen, color, pygame.Rect(x, y, w, h))

            if Q is not None and env.array[r, c] != 1:
                best_action_idx = int(np.argmax(Q[r, c]))
                direction = agent.actions[best_action_idx]
                center_x = x + w // 2
                center_y = y + h // 2
                _draw_arrow(screen, center_x, center_y, direction)

    ar, ac = agent.position
    ax = int(ac * cell_w)
    ay = int(ar * cell_h)
    pygame.draw.rect(screen, (255, 0, 0), pygame.Rect(ax, ay, int(cell_w), int(cell_h)))

    for r in range(rows + 1):
        y = int(r * cell_h)
        pygame.draw.line(screen, (0, 0, 0), (0, y), (size, y), 1)
    for c in range(cols + 1):
        x = int(c * cell_w)
        pygame.draw.line(screen, (0, 0, 0), (x, 0), (x, size), 1)

    pygame.display.flip()

    waiting = True
    while waiting:
        event = pygame.event.wait()
        if event.type == pygame.QUIT:
            waiting = False
        elif event.type == pygame.KEYDOWN:
            waiting = False
