"""Seedable Snake and its pixel conventions. Positions are (row, column)."""

import numpy as np

ACTIONS = ("up", "right", "down", "left")
DIR = ((-1, 0), (0, 1), (1, 0), (0, -1))
BG, BODY, HEAD, FOOD, END = range(5)
PALETTE = np.array(
    [(18, 23, 34), (43, 153, 111), (117, 246, 184), (255, 175, 57), (229, 67, 175)],
    dtype=np.uint8,
)


class Snake:
    def __init__(self, size=8, seed=0):
        if not 4 <= size <= 32:
            raise ValueError("board size must be 4 through 32")
        self.size = size
        self.rng = np.random.default_rng(seed)
        self.pixel_cells = np.arange(64) * size // 64
        self.reset()

    def reset(self):
        n = self.size
        self.direction = int(self.rng.integers(4))
        dy, dx = DIR[self.direction]
        cells = [
            (y, x)
            for y in range(n)
            for x in range(n)
            if 0 <= y - 2 * dy < n
            and 0 <= x - 2 * dx < n
            and 0 <= y + dy < n
            and 0 <= x + dx < n
        ]
        y, x = cells[int(self.rng.integers(len(cells)))]
        self.body = [(y - i * dy, x - i * dx) for i in range(3)]
        self.done = False
        self._food()
        return self.render()

    def _food(self):
        occupied = set(self.body)
        free = [
            (y, x)
            for y in range(self.size)
            for x in range(self.size)
            if (y, x) not in occupied
        ]
        self.food = free[int(self.rng.integers(len(free)))] if free else None

    def next_cell(self, a):
        dy, dx = DIR[a]
        y, x = self.body[0]
        return y + dy, x + dx

    def safe(self, pos):
        y, x = pos
        return (
            0 <= y < self.size
            and 0 <= x < self.size
            and pos not in (self.body if pos == self.food else self.body[:-1])
        )

    def step(self, action):
        if self.done or not 0 <= action < 4:
            raise ValueError("reset after terminal and supply an action in [0,3]")
        if action != (self.direction + 2) % 4:
            self.direction = int(action)
        pos = self.next_cell(self.direction)
        if not self.safe(pos):
            self.done = True
        else:
            self.body.insert(0, pos)
            if pos == self.food:
                self._food()
                self.done = self.food is None
            else:
                self.body.pop()
        return self.render(), self.done

    def render(self):
        grid = np.zeros((self.size, self.size), np.uint8)
        for pos in self.body[1:]:
            grid[pos] = BODY
        grid[self.body[0]] = HEAD
        if self.food is not None:
            grid[self.food] = FOOD
        img = PALETTE[grid[self.pixel_cells[:, None], self.pixel_cells]]
        if self.done:
            img[:4, :4] = PALETTE[END]
        return img


def bot(g, rng, mode):
    if mode == "random" or rng.random() < 0.12:
        return int(rng.integers(4))
    legal = [
        a for a in range(4) if a != (g.direction + 2) % 4 and g.safe(g.next_cell(a))
    ]
    if not legal:
        return g.direction
    if mode == "wander" or rng.random() < 0.20:
        return int(rng.choice(legal))
    rng.shuffle(legal)
    return min(
        legal, key=lambda a: sum(abs(u - v) for u, v in zip(g.next_cell(a), g.food))
    )


def terminal(img):
    diff = img[:4, :4].astype(np.float32) - PALETTE[END]
    return bool(((diff**2).mean(axis=-1) < 45**2).mean() >= 0.75)
