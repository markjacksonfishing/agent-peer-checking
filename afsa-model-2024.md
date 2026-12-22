# Adaptive Flock Simulation Algorithm (AFSA): original model note

This is the model note the simulation started from, dated May 25, 2024. It is
kept as written. `sim.py` departs from it in the ways listed in the README.

---

The mathematical model for the Adaptive Flock Simulation Algorithm (AFSA) will integrate the core behaviors (Separation, Alignment, Cohesion, Obstacle Avoidance, Goal Seeking) and apply them within a simulation environment. Here’s a detailed outline of the mathematical model:

### Mathematical Model for AFSA

#### Notations
- \( \mathbf{p}_i \): Position of agent \( i \)
- \( \mathbf{v}_i \): Velocity of agent \( i \)
- \( \mathbf{p}_j \): Position of neighbor agent \( j \)
- \( \mathbf{v}_j \): Velocity of neighbor agent \( j \)
- \( \mathcal{N}(i) \): Set of neighbors of agent \( i \) within a certain radius
- \( \mathbf{o}_k \): Position of obstacle \( k \)
- \( \mathbf{g} \): Goal position
- \( \Delta t \): Time step
- \( w_{\text{sep}}, w_{\text{ali}}, w_{\text{coh}}, w_{\text{obs}}, w_{\text{goal}} \): Weights for each behavior

### 1. Separation
Agents avoid crowding neighbors to prevent collisions.

\[ \mathbf{F}_{\text{sep}} = \sum_{j \in \mathcal{N}(i)} \frac{\mathbf{p}_i - \mathbf{p}_j}{|\mathbf{p}_i - \mathbf{p}_j|^2} \]

### 2. Alignment
Agents align their velocity with the average heading of their neighbors.

\[ \mathbf{F}_{\text{ali}} = \frac{1}{|\mathcal{N}(i)|} \sum_{j \in \mathcal{N}(i)} \mathbf{v}_j - \mathbf{v}_i \]

### 3. Cohesion
Agents steer towards the average position of their neighbors.

\[ \mathbf{c}_i = \frac{1}{|\mathcal{N}(i)|} \sum_{j \in \mathcal{N}(i)} \mathbf{p}_j \]
\[ \mathbf{F}_{\text{coh}} = \mathbf{c}_i - \mathbf{p}_i \]

### 4. Obstacle Avoidance (Optional)
Agents detect and avoid obstacles in their path.

\[ \mathbf{F}_{\text{obs}} = \sum_{k \in \mathcal{O}} \frac{\mathbf{p}_i - \mathbf{o}_k}{|\mathbf{p}_i - \mathbf{o}_k|^2} \]

### 5. Goal Seeking (Optional)
Agents move towards a specified goal.

\[ \mathbf{F}_{\text{goal}} = \mathbf{g} - \mathbf{p}_i \]

### 6. Combined Force
The total force acting on each agent is a weighted sum of all behaviors.

\[ \mathbf{F}_i = w_{\text{sep}} \mathbf{F}_{\text{sep}} + w_{\text{ali}} \mathbf{F}_{\text{ali}} + w_{\text{coh}} \mathbf{F}_{\text{coh}} + w_{\text{obs}} \mathbf{F}_{\text{obs}} + w_{\text{goal}} \mathbf{F}_{\text{goal}} \]

### 7. Update Rules
Update the velocity and position of each agent at each time step.

#### Velocity Update
\[ \mathbf{v}_i(t + \Delta t) = \mathbf{v}_i(t) + \mathbf{F}_i \Delta t \]

#### Position Update
\[ \mathbf{p}_i(t + \Delta t) = \mathbf{p}_i(t) + \mathbf{v}_i(t + \Delta t) \Delta t \]

### 8. Simulation Loop
Run the simulation iteratively, updating positions and velocities at each time step.

### Pseudocode
Here's a pseudocode implementation of the model:

```python
class Agent:
    def __init__(self, position, velocity):
        self.position = position
        self.velocity = velocity

    def update(self, neighbors, obstacles, goal):
        F_sep = self.calculate_separation_force(neighbors)
        F_ali = self.calculate_alignment_force(neighbors)
        F_coh = self.calculate_cohesion_force(neighbors)
        F_obs = self.calculate_obstacle_avoidance_force(obstacles) if obstacles else 0
        F_goal = self.calculate_goal_seeking_force(goal) if goal else 0

        F_total = (w_sep * F_sep + w_ali * F_ali + w_coh * F_coh +
                   w_obs * F_obs + w_goal * F_goal)
        self.velocity += F_total * delta_t
        self.position += self.velocity * delta_t

    def calculate_separation_force(self, neighbors):
        force = sum((self.position - neighbor.position) / 
                    np.linalg.norm(self.position - neighbor.position)**2 
                    for neighbor in neighbors)
        return force

    def calculate_alignment_force(self, neighbors):
        average_velocity = sum(neighbor.velocity for neighbor in neighbors) / len(neighbors)
        return average_velocity - self.velocity

    def calculate_cohesion_force(self, neighbors):
        center_of_mass = sum(neighbor.position for neighbor in neighbors) / len(neighbors)
        return center_of_mass - self.position

    def calculate_obstacle_avoidance_force(self, obstacles):
        force = sum((self.position - obstacle.position) / 
                    np.linalg.norm(self.position - obstacle.position)**2 
                    for obstacle in obstacles)
        return force

    def calculate_goal_seeking_force(self, goal):
        return goal - self.position

def simulate(agents, obstacles, goal, time_steps):
    for _ in range(time_steps):
        for agent in agents:
            neighbors = get_neighbors(agent, agents)
            agent.update(neighbors, obstacles, goal)
        observe_and_analyze(agents)

# Initialize agents, obstacles, and goals
agents = [Agent(initial_position, initial_velocity) for _ in range(num_agents)]
obstacles = [...]  # Define obstacles if any
goal = ...  # Define goal if any

# Run the simulation
simulate(agents, obstacles, goal, time_steps)
```

### Explanation
1. **Initialization**: Agents are initialized with positions and velocities.
2. **Neighbor Detection**: Each agent detects its neighbors within a specified radius.
3. **Force Calculation**: Forces due to separation, alignment, cohesion, obstacle avoidance, and goal seeking are calculated.
4. **Velocity and Position Update**: Agents update their velocities and positions based on the combined force.
5. **Iteration**: The process repeats for a defined number of time steps, continuously updating agent states and observing emergent behaviors.

This mathematical model provides a structured framework for implementing the AFSA, ensuring agents interact in a way that mimics natural flocking behaviors while achieving specific operational goals.