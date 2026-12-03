In this project, we address the task of learning control policies for text-based games using reinforcement learning. 

In these games, all interactions between players and the virtual world are through text. The current world state is described by elaborate text, and the underlying state is not directly observable. Players read descriptions of the state and respond with natural language commands to take actions.

In order to design an autonomous game player, we will employ a reinforcement learning framework to learn command policies using game rewards as feedback. Since the state observable to the player is described in text, we have to choose a mechanism that maps text descriptions into vector representations. A naive approach is to create a map that assigns a unique index for each text description. However, such approach becomes difficult to implement when the number of textual state descriptions are huge. An alternative method is to use a bag- of-words representation derived from the text description. 

This project requires the following tasks:
- Implement the tabular Q-learning algorithm for a simple setting where each text description is associated with a unique index.
- Implement the Q-learning algorithm with linear approximation architecture, using bag-of-words representation for textual state description. 
- Implement a deep Q-network.
- Use Q-learning algorithms on the environment game.

Consider a text-based game represented by the tuple $\langle \mathcal{H}, \mathcal{C}, \mathcal{P}, \mathcal{R}, \gamma, \Psi \rangle$. $\mathcal{H}$ is the set of all possible game states. The actions taken by the player are multi-word natural language commands consisting of single action-object pairs: 
$$\mathcal{C} = \{(a, b) \mid a \in \mathcal{A}, b \in \mathcal{O}\}$$
where $\mathcal{A}$ is the set of actions and $\mathcal{O}$ is the set of target objects.

* **Transition Probability**: $\mathcal{P}(h' \mid h, a, b)$ is the probability of transitioning from hidden state $h \in \mathcal{H}$ to $h' \in \mathcal{H}$ when command $c = (a, b)$ is executed.
* **Reward Function**: $\mathcal{R}(h, a, b)$ is the deterministic immediate reward received by the agent.
* **Observation Function**: Since state $h$ is hidden, the player receives a varying textual description $s \in \mathcal{S}$ generated according to a stochastic mapping $\Psi(h) \to s$. We assume that each observable text description $s$ corresponds uniquely to a hidden state $h(s) \in \mathcal{H}$.

#### Learning Goal
The objective of the player is to find a policy $\pi(c \mid s)$ that maps state descriptions to action commands in a way that maximizes the expected cumulative discounted reward from any initial state:
$$\max_{\pi} \mathbb{E}_{\pi} \left[ \sum_{t=0}^{\infty} \gamma^t R_t \right]$$
where $\gamma \in [0, 1)$ is the discount factor.

#### Optimal Expected Value and Q-Function
* **Optimal State-Value Function** $V^*(s)$ represents the maximum expected cumulative discounted reward starting from state $s$:
$$V^*(s) = \max_{\pi} \mathbb{E}_{\pi} \left[ \sum_{k=0}^{\infty} \gamma^k R_{t+k} \;\middle|\; S_t = s \right]$$

* **Optimal Action-Value Function** $Q^*(s, a, b)$ represents the maximum expected discounted reward after taking action $(a, b)$ in state $s$ and thereafter following an optimal policy:
$$Q^*(s, a, b) = \mathcal{R}(h(s), a, b) + \gamma \sum_{s' \in \mathcal{S}} \mathcal{P}(h(s') \mid h(s), a, b) V^*(s')$$

By substituting $V^*(s') = \max_{(a', b')} Q^*(s', a', b')$, we obtain the **Bellman Optimality Equation for $Q^*$**:
$$Q^*(s, a, b) = \mathcal{R}(h(s), a, b) + \gamma \sum_{s' \in \mathcal{S}} \mathcal{P}(h(s') \mid h(s), a, b) \max_{(a', b')} Q^*(s', a', b')$$
