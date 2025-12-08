import numpy as np

# Tuples of (state, reward) in a 2D grid
world_grid = [
    [(1, 0), (2, 0), (3, -10)],
    [(4, 0), (5, 0), (6, 100)]
]

actions = ['left', 'right', 'up', 'down']
R = [0, 0, -10, 0, 0, 100]

class QLearningAgent():
    def __init__(self, world_grid, actions, R, discount_factor=0.9, lr=1.0, epsilon=0.1, state_start=None, state_goal=None):
        self.state_start = self.state_random() if state_start is None else state_start
        self.state_goal = self.state_random() if state_goal is None else state_goal
        self.state = self.state_start
        self.world_grid = world_grid
        self.actions = actions
        self.discount_factor = discount_factor # Gamma
        self.lr = lr # Alpha
        self.epsilon = epsilon # Exploration rate

        # Q and R matrices for Q-learning
        self.Q = np.zeros((len(world_grid[0]) + len(world_grid[1]), len(actions)))
        self.R = R

    
    def epsilon_greedy(self, epsilon):
        action_new = None

        if np.random.rand() < epsilon: # Explore
            action_new = np.random.randint(len(self.actions))
        else: # Exploit (Use max in Q table)
            action_new = self._get_q_actions(self.state).argmax()

        return action_new
    
    def learning_step(self):
        # Pick a new action based on epsilon-greedy
        action_new = self.epsilon_greedy(self.epsilon)
        state_new = self.get_state_from_action(action_new)
        reward = self.R[state_new - 1]
        next_best = np.max(self.Q[state_new - 1])
        
        # Q-learning update rule
        self.Q[self.get_state(), action_new] += self.lr * (reward + self.discount_factor * next_best - self.Q[self.get_state(), action_new])
        
        # Update state
        self.set_state(state_new)

    def train_agent(self, n_episodes, max_steps):
        for episode in range(n_episodes):
            # Reset agent
            self.set_state(self.state_random())
            step = 0

            # Learn until agent is in goal-state or max_steps exceeded
            while self.state != self.state_goal and step < max_steps:
                self.learning_step()
                step += 1

    def print_policy(self):
        for y in range(2):
            for x in range(3):
                state = (x + y * 3)
                action_best = self.actions[np.argmax(self.Q[state])]
                if state + 1 == self.state_goal:
                    print('G', end=' ')
                elif state + 1 == self.state_start:
                    print(f'{action_best}(S)', end=' ')
                else:
                    print(action_best, end=' ')
            print()
    
    def _get_q_actions(self, state):
        return self.Q[self.get_state_index(state)]
    
    def get_state_from_action(self, action):
        state_new = None

        if self.actions[action] == 'left':
            state_new = self.move_agent(-1, 0)
        elif self.actions[action] == 'right':
            state_new = self.move_agent(1, 0)
        elif self.actions[action] == 'up':
            state_new = self.move_agent(0, -1)
        elif self.actions[action] == 'down':
            state_new = self.move_agent(0, 1)

        return state_new
            
    def get_row(self, state):
        if state >= 1 and state <= 3:
            return 0
        elif state >= 4 and state <= 6:
            return 1
        
    def get_col(self, state):
        if state == 1 or state == 4:
            return 0
        elif state == 2 or state == 5:
            return 1
        elif state == 3 or state == 6:
            return 2

    def move_agent(self, x_steps, y_steps):
        x = self.get_col(self.state)
        y = self.get_row(self.state)

        x += x_steps
        y += y_steps

        if x < 0 or x > 2:
            x -= x_steps
        if y < 0 or y > 1:
            y -= y_steps

        return (x + y * 3) + 1


    def get_state_index(self, state):
        return state - 1
    
    def get_state(self):
        return self.get_state_index(self.state)
    
    def set_state(self, state):
        self.state = state

    def state_random(self):
        return np.random.randint(1, 6)

# Goal = 6
agent = QLearningAgent(world_grid, actions, R, state_goal=6)
agent.train_agent(10000, 500)
agent.print_policy()