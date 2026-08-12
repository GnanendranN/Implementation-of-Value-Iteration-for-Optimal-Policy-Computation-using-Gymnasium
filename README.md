# Implementation-of-Value-Iteration-for-Optimal-Policy-Computation-using-Gymnasium

---
## Aim

To implement the **Value Iteration** algorithm for solving a finite Markov Decision Process using the Gymnasium `FrozenLake-v1` environment, and to compute the optimal state-value function and optimal policy using the Bellman optimality equation.

---

## Problem Statement


Determine the optimal state-value function and the corresponding optimal policy for the FrozenLake-v1 environment using the Value Iteration algorithm.

The objective is to repeatedly apply the Bellman optimality equation to update the value of each state until convergence. Once the optimal state-value function V∗(s) is obtained, derive the optimal policy by selecting the action that maximizes the expected future reward in every state.



## Software Requirements

Install the required Python packages:
```
pip install gymnasium numpy
```

## Environment Description


The experiment uses the **FrozenLake-v1** environment from Gymnasium.

FrozenLake is a grid-based reinforcement learning environment where the agent starts from a start state and tries to reach the goal while avoiding holes.

For the default **4 × 4 FrozenLake** map:

| Component | Description |
|---|---|
| Observation Space | 16 discrete states |
| Action Space | 4 discrete actions |
| Actions | 0 = Left, 1 = Down, 2 = Right, 3 = Up |
| Reward | +1 for reaching the goal, 0 otherwise |
| Terminal States | Goal state and holes |
| Transition Model | Stochastic (slippery environment) |

## MDP Representation

The FrozenLake environment can be represented as a **Markov Decision Process (MDP)** defined by the tuple:

\[
(S, A, P, R, \gamma)
\]

Where:

| Symbol | Meaning |
|---|---|
| \(S\) | Set of states |
| \(A\) | Set of actions |
| \(P(s' \mid s,a)\) | Transition probability from state \(s\) to state \(s'\) after taking action \(a\) |
| \(R(s,a,s')\) | Immediate reward received after the transition |
| \(\gamma\) | Discount factor |

The objective of Value Iteration is to compute the optimal state-value function:

\[
V^*(s)
\]

and derive the optimal policy:

\[pi^*(s)=argmax_a Q(s,a)\]

---

## Theory

Value Iteration is a dynamic programming algorithm used to compute the optimal policy for a finite Markov Decision Process.

Instead of evaluating a fixed policy, Value Iteration repeatedly updates the value of each state by selecting the action that produces the maximum expected future reward. The algorithm continues until the value function converges.

The Bellman optimality equation is

```math
V^*(s)=
\max_a
\sum_{s'}
P(s'|s,a)
\left[
R(s,a,s')+\gamma V^*(s')
\right]
```

Where:

| Symbol | Meaning |
|---|---|
| \(s\) | Current state |
| \(a\) | Action |
| \(s'\) | Next state |
| \(P(s' \mid s,a)\) | Transition probability |
| \(R(s,a,s')\) | Immediate reward |
| \(\gamma\) | Discount factor |
| \(V^*(s)\) | Optimal state-value function |

After convergence, the optimal policy is obtained by selecting the action that maximizes the expected return for each state.

---


## Algorithm


1. Create the FrozenLake-v1 environment using Gymnasium.
2. Access the environment transition model.
3. Initialize the value function \(V(s)=0\) for all states.
4. For every state:
   - Compute the expected return for each possible action.
   - Apply the Bellman optimality equation.
   - Update the state value with the maximum action value.
5. Repeat the above process until the maximum change in the value function becomes smaller than the convergence threshold.
6. Derive the optimal policy by selecting the action with the highest action value for every state.
7. Display the optimal state-value function and optimal policy.

--- 


## Python Program

```python

# -------------------------------------------------
# Value Iteration Algorithm
# -------------------------------------------------
def value_iteration(env, gamma=0.99, theta=1e-8):
    iteration = 0
    V = np.zeros(len(env), dtype = np.float64)

    while True:
        iteration += 1
        q = np.zeros((len(env), len(env[0])), dtype = np.float64)

        for s in range(num_states):
            for a in range(num_actions):
                for prob, next_state, reward, done in env[s][a]:
                    q[s][a] += prob * (reward + gamma * V[next_state] * (not done))
            
        V_new = np.max(q, axis=1)

        if np.max(np.abs(V - V_new)) < theta:
            V = V_new
            break

        V = V_new
        

    policy = np.argmax(q, axis=1)
    return V, policy, iteration


```

---

## Output

### Case 1:
```
env_desc = [
    "SFFF",
    "FHFH",
    "FFFH",
    "HFFG"
]
```
![alt text](./output1.png)

### Case 2:
```
env_desc = [
    "FFSF",
    "FHFH",
    "FFFH",
    "HGFH"
]
```
![alt text](output2.png)

## Result

The Value Iteration algorithm was successfully implemented using the Gymnasium FrozenLake-v1 environment. The optimal state-value function and the corresponding optimal policy were computed by repeatedly applying the Bellman optimality equation until convergence.


---

## Inference

The Value Iteration algorithm successfully computed the optimal state-value function and optimal policy for the FrozenLake-v1 environment. The value function converged after several iterations, indicating that the Bellman optimality updates had reached a stable solution. States closer to the goal obtained higher values, while states leading to holes or unfavorable paths received lower values. The derived policy provides the optimal action for each state, enabling the agent to maximize the expected cumulative reward in the FrozenLake environment.

---