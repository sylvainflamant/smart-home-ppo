import torch
import torch.nn as nn
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from gymnasium import spaces
from typing import Dict, Any, Optional


class WaterHeaterFeatureExtractor(BaseFeaturesExtractor):
    """
    Custom feature extractor for water heater observations
    """
    
    def __init__(self, observation_space: spaces.Box, features_dim: int = 128):
        super().__init__(observation_space, features_dim)
        
        # Input: [temp, hour, day_of_week, electricity_price, demand_forecast]
        input_dim = observation_space.shape[0]
        
        self.feature_net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, features_dim),
            nn.ReLU()
        )
    
    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.feature_net(observations)


class WaterHeaterPolicy(ActorCriticPolicy):
    """
    Custom policy for water heater control
    """
    
    def __init__(self, *args, **kwargs):
        # Use custom feature extractor
        kwargs['features_extractor_class'] = WaterHeaterFeatureExtractor
        kwargs['features_extractor_kwargs'] = {'features_dim': 128}
        
        super().__init__(*args, **kwargs)


class PPOWaterHeaterAgent:
    """
    PPO Agent specifically designed for water heater control with GPU support
    """
    
    def __init__(self, env, config: Optional[Dict[str, Any]] = None):
        self.env = env
        self.config = config or {}
        
        # PPO hyperparameters
        self.learning_rate = self.config.get('learning_rate', 3e-4)
        self.n_steps = self.config.get('n_steps', 2048)
        self.batch_size = self.config.get('batch_size', 64)
        self.n_epochs = self.config.get('n_epochs', 10)
        self.gamma = self.config.get('gamma', 0.99)
        self.gae_lambda = self.config.get('gae_lambda', 0.95)
        self.clip_range = self.config.get('clip_range', 0.2)
        self.ent_coef = self.config.get('ent_coef', 0.01)
        self.vf_coef = self.config.get('vf_coef', 0.5)
        
        # Device configuration
        self.device = self.config.get('device', 'auto')
        if self.device == 'auto':
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize PPO agent with device support
        self.model = PPO(
            policy=WaterHeaterPolicy,
            env=env,
            learning_rate=self.learning_rate,
            n_steps=self.n_steps,
            batch_size=self.batch_size,
            n_epochs=self.n_epochs,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            clip_range=self.clip_range,
            ent_coef=self.ent_coef,
            vf_coef=self.vf_coef,
            verbose=1,
            tensorboard_log="./logs/tensorboard/",
            device=self.device
        )
        
        # Move policy to specified device
        if hasattr(self.model, 'policy') and self.device.type == 'cuda':
            try:
                self.model.policy = self.model.policy.to(self.device)
                print(f"✅ PPO policy moved to {self.device}")
            except Exception as e:
                print(f"⚠️  Could not move policy to GPU: {e}")
                self.device = torch.device("cpu")
    
    def train(self, total_timesteps: int = 100000):
        """Train the PPO agent"""
        print(f"Starting training for {total_timesteps} timesteps...")
        self.model.learn(total_timesteps=total_timesteps)
        print("Training completed!")
    
    def save(self, path: str):
        """Save the trained model"""
        self.model.save(path)
        print(f"Model saved to {path}")
    
    def load(self, path: str):
        """Load a trained model"""
        self.model = PPO.load(path, env=self.env)
        print(f"Model loaded from {path}")
    
    def predict(self, observation, deterministic: bool = True):
        """Make a prediction"""
        action, _ = self.model.predict(observation, deterministic=deterministic)
        return action
    
    def evaluate(self, n_episodes: int = 10) -> Dict[str, float]:
        """Evaluate the agent performance"""
        total_rewards = []
        total_costs = []
        comfort_violations = []
        
        for episode in range(n_episodes):
            obs, _ = self.env.reset()
            episode_reward = 0
            episode_cost = 0
            episode_violations = 0
            done = False
            
            while not done:
                action = self.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated
                
                episode_reward += reward
                episode_cost += info.get('energy_cost', 0)
                if info.get('temperature', 0) < self.env.min_temp:
                    episode_violations += 1
            
            total_rewards.append(episode_reward)
            total_costs.append(episode_cost)
            comfort_violations.append(episode_violations)
        
        return {
            'mean_reward': np.mean(total_rewards),
            'std_reward': np.std(total_rewards),
            'mean_cost': np.mean(total_costs),
            'std_cost': np.std(total_costs),
            'mean_violations': np.mean(comfort_violations),
            'std_violations': np.std(comfort_violations)
        }