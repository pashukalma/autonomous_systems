In this project, we address the task of learning control policies for text-based games using reinforcement learning. 

In these games, all interactions between players and the virtual world are through text. The current world state is described by elaborate text, and the underlying state is not directly observable. Players read descriptions of the state and respond with natural language commands to take actions.

In order to design an autonomous game player, we will employ a reinforcement learning framework to learn command policies using game rewards as feedback. Since the state observable to the player is described in text, we have to choose a mechanism that maps text descriptions into vector representations. A naive approach is to create a map that assigns a unique index for each text description. However, such approach becomes difficult to implement when the number of textual state descriptions are huge. An alternative method is to use a bag- of-words representation derived from the text description. 

This project requires the following tasks:
- Implement the tabular Q-learning algorithm for a simple setting where each text description is associated with a unique index.
- Implement the Q-learning algorithm with linear approximation architecture, using bag-of-words representation for textual state description. 
- Implement a deep Q-network.
- Use Q-learning algorithms on the environment game.

