import numpy as np
from typing import Dict, Any, Optional, Tuple
import pickle
import os


class NumpyNeuralNetwork:
    """Simple neural network implementation using only numpy"""
    
    def __init__(self, layers: list, activation='relu', learning_rate=0.001):
        self.layers = layers
        self.activation = activation
        self.learning_rate = learning_rate
        
        # Initialize weights and biases
        self.weights = []
        self.biases = []
        
        for i in range(len(layers) - 1):
            # Xavier initialization
            w = np.random.randn(layers[i], layers[i+1]) * np.sqrt(2.0 / layers[i])
            b = np.zeros((1, layers[i+1]))
            self.weights.append(w)
            self.biases.append(b)
    
    def _activation_function(self, x):
        if self.activation == 'relu':
            return np.maximum(0, x)
        elif self.activation == 'tanh':
            return np.tanh(x)
        elif self.activation == 'sigmoid':
            return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
        else:
            return x  # linear
    
    def _activation_derivative(self, x):
        if self.activation == 'relu':
            return (x > 0).astype(float)
        elif self.activation == 'tanh':
            return 1 - np.tanh(x)**2
        elif self.activation == 'sigmoid':
            s = self._activation_function(x)
            return s * (1 - s)
        else:
            return np.ones_like(x)  # linear
    
    def forward(self, x):
        """Forward pass through the network"""
        self.activations = [x]
        self.z_values = []
        
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = np.dot(self.activations[-1], w) + b
            self.z_values.append(z)
            
            if i == len(self.weights) - 1:  # Output layer
                a = z  # Linear output
            else:
                a = self._activation_function(z)
            
            self.activations.append(a)
        
        return self.activations[-1]
    
    def backward(self, y_true, y_pred):
        """Backward pass to compute gradients"""
        m = y_true.shape[0]
        
        # Output layer error
        dz = y_pred - y_true
        
        dw_list = []
        db_list = []
        
        # Backpropagate through layers
        for i in reversed(range(len(self.weights))):
            dw = np.dot(self.activations[i].T, dz) / m
            db = np.sum(dz, axis=0, keepdims=True) / m
            
            dw_list.insert(0, dw)
            db_list.insert(0, db)
            
            if i > 0:  # Not input layer
                da_prev = np.dot(dz, self.weights[i].T)
                dz = da_prev * self._activation_derivative(self.z_values[i-1])
        
        return dw_list, db_list
    
    def update_weights(self, dw_list, db_list):
        """Update weights using gradients"""
        for i, (dw, db) in enumerate(zip(dw_list, db_list)):
            self.weights[i] -= self.learning_rate * dw
            self.biases[i] -= self.learning_rate * db


class NumpyPPOAgent:
    """PPO Agent implementation using only numpy"""
    
    def __init__(self, state_dim: int, action_dim: int, config: Optional[Dict[str, Any]] = None):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.config = config or {}
        
        # PPO hyperparameters
        self.learning_rate = self.config.get('learning_rate', 3e-4)
        self.gamma = self.config.get('gamma', 0.99)
        self.gae_lambda = self.config.get('gae_lambda', 0.95)
        self.clip_range = self.config.get('clip_range', 0.2)
        self.entropy_coef = self.config.get('entropy_coef', 0.01)
        self.value_coef = self.config.get('value_coef', 0.5)
        self.n_epochs = self.config.get('n_epochs', 4)
        self.batch_size = self.config.get('batch_size', 64)
        
        # Networks
        hidden_size = self.config.get('hidden_size', 64)
        
        # Policy network (actor)
        self.policy_net = NumpyNeuralNetwork(
            [state_dim, hidden_size, hidden_size, action_dim],
            activation='relu',
            learning_rate=self.learning_rate
        )
        
        # Value network (critic)
        self.value_net = NumpyNeuralNetwork(
            [state_dim, hidden_size, hidden_size, 1],
            activation='relu',
            learning_rate=self.learning_rate
        )
        
        # Experience buffer
        self.reset_buffer()
    
    def reset_buffer(self):
        """Reset experience buffer"""
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.dones = []
    
    def get_action_and_value(self, state: np.ndarray) -> Tuple[int, float, float]:
        """Get action, value, and log probability"""
        state = state.reshape(1, -1)
        
        # Get policy logits
        logits = self.policy_net.forward(state)
        
        # Softmax for action probabilities
        exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        
        # Sample action
        action = np.random.choice(self.action_dim, p=probs[0])
        
        # Log probability of chosen action
        log_prob = np.log(probs[0, action] + 1e-8)
        
        # Get value
        value = self.value_net.forward(state)[0, 0]
        
        return action, value, log_prob
    
    def get_value(self, state: np.ndarray) -> float:
        """Get state value"""
        state = state.reshape(1, -1)
        return self.value_net.forward(state)[0, 0]
    
    def store_transition(self, state, action, reward, value, log_prob, done):
        """Store transition in buffer"""
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.values.append(value)
        self.log_probs.append(log_prob)
        self.dones.append(done)
    
    def compute_gae(self, next_value: float = 0.0):
        """Compute Generalized Advantage Estimation"""
        advantages = []
        returns = []
        
        gae = 0
        for i in reversed(range(len(self.rewards))):
            if i == len(self.rewards) - 1:
                next_non_terminal = 1.0 - self.dones[i]
                next_val = next_value
            else:
                next_non_terminal = 1.0 - self.dones[i]
                next_val = self.values[i + 1]
            
            delta = self.rewards[i] + self.gamma * next_val * next_non_terminal - self.values[i]
            gae = delta + self.gamma * self.gae_lambda * next_non_terminal * gae
            
            advantages.insert(0, gae)
            returns.insert(0, gae + self.values[i])
        
        return np.array(advantages), np.array(returns)
    
    def update(self, next_value: float = 0.0):
        """Update policy and value networks using PPO"""
        if len(self.states) == 0:
            return
        
        # Convert to numpy arrays
        states = np.array(self.states)
        actions = np.array(self.actions)
        old_log_probs = np.array(self.log_probs)
        old_values = np.array(self.values)
        
        # Compute advantages and returns
        advantages, returns = self.compute_gae(next_value)
        
        # Normalize advantages
        advantages = (advantages - np.mean(advantages)) / (np.std(advantages) + 1e-8)
        
        # PPO update for multiple epochs
        for epoch in range(self.n_epochs):
            # Shuffle data
            indices = np.random.permutation(len(states))
            
            # Mini-batch updates
            for start in range(0, len(states), self.batch_size):
                end = min(start + self.batch_size, len(states))
                batch_indices = indices[start:end]
                
                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                
                # Forward pass through policy network
                logits = self.policy_net.forward(batch_states)
                exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
                probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
                
                # Current log probabilities
                current_log_probs = np.log(probs[np.arange(len(batch_actions)), batch_actions] + 1e-8)
                
                # Ratio for PPO
                ratio = np.exp(current_log_probs - batch_old_log_probs)
                
                # PPO clipped objective
                surr1 = ratio * batch_advantages
                surr2 = np.clip(ratio, 1 - self.clip_range, 1 + self.clip_range) * batch_advantages
                policy_loss = -np.mean(np.minimum(surr1, surr2))
                
                # Entropy bonus
                entropy = -np.mean(np.sum(probs * np.log(probs + 1e-8), axis=1))
                
                # Value loss
                values = self.value_net.forward(batch_states).flatten()
                value_loss = np.mean((values - batch_returns) ** 2)
                
                # Update policy network
                # Approximate gradient for policy loss
                policy_grad = np.zeros_like(logits)
                for i, action in enumerate(batch_actions):
                    policy_grad[i, action] = -batch_advantages[i] * (1 - probs[i, action])
                
                # Backprop through policy network (simplified)
                self.policy_net.backward(logits, logits + self.learning_rate * policy_grad)
                
                # Update value network
                value_targets = batch_returns.reshape(-1, 1)
                value_preds = values.reshape(-1, 1)
                dw_list, db_list = self.value_net.backward(value_targets, value_preds)
                self.value_net.update_weights(dw_list, db_list)
        
        # Clear buffer
        self.reset_buffer()
    
    def act(self, state: np.ndarray, deterministic: bool = False) -> int:
        """Choose action (for evaluation)"""
        state = state.reshape(1, -1)
        logits = self.policy_net.forward(state)
        
        if deterministic:
            return np.argmax(logits[0])
        else:
            exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            return np.random.choice(self.action_dim, p=probs[0])
    
    def save(self, filepath: str):
        """Save the agent"""
        agent_data = {
            'policy_weights': self.policy_net.weights,
            'policy_biases': self.policy_net.biases,
            'value_weights': self.value_net.weights,
            'value_biases': self.value_net.biases,
            'config': self.config
        }
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath + '.pkl', 'wb') as f:
            pickle.dump(agent_data, f)
        
        print(f"Agent saved to {filepath}.pkl")
    
    def load(self, filepath: str):
        """Load the agent"""
        with open(filepath + '.pkl', 'rb') as f:
            agent_data = pickle.load(f)
        
        self.policy_net.weights = agent_data['policy_weights']
        self.policy_net.biases = agent_data['policy_biases']
        self.value_net.weights = agent_data['value_weights']
        self.value_net.biases = agent_data['value_biases']
        
        print(f"Agent loaded from {filepath}.pkl")