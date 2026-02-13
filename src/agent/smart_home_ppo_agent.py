import torch
import torch.nn as nn
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.policies import MultiInputActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.distributions import MultiCategoricalDistribution
from gymnasium import spaces
from typing import Dict, Any, Optional, Tuple
import torch.nn.functional as F


class SmartHomeFeatureExtractor(BaseFeaturesExtractor):
    """
    Advanced feature extractor for smart home water heating with 35+ inputs
    """
    
    def __init__(self, observation_space: spaces.Box, features_dim: int = 256):
        super().__init__(observation_space, features_dim)
        
        # Input: 35 dimensional observation vector
        input_dim = observation_space.shape[0]
        
        # Multi-layer feature extraction network
        self.feature_net = nn.Sequential(
            # Input layer with batch normalization
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.1),
            
            # Hidden layers with residual connections
            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.1),
            
            nn.Linear(256, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.1),
            
            # Output layer
            nn.Linear(256, features_dim),
            nn.ReLU()
        )
        
        # Specialized sub-networks for different input groups
        self.temp_encoder = nn.Sequential(
            nn.Linear(3, 32),  # Tank temperatures
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU()
        )
        
        self.time_encoder = nn.Sequential(
            nn.Linear(5, 32),  # Time and scheduling
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU()
        )
        
        self.people_encoder = nn.Sequential(
            nn.Linear(16, 64),  # Household members (4 people × 4 features)
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU()
        )
        
        self.appliance_encoder = nn.Sequential(
            nn.Linear(6, 32),  # Appliance states
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU()
        )
        
        # Fusion network
        self.fusion_net = nn.Sequential(
            nn.Linear(32 + 32 + 64 + 32 + 4 + 1, features_dim),  # Specialized encoders + env + vacation
            nn.ReLU(),
            nn.Linear(features_dim, features_dim),
            nn.ReLU()
        )
    
    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        # Split observations into semantic groups
        batch_size = observations.shape[0]
        
        # Tank temperatures (0:3)
        temp_features = self.temp_encoder(observations[:, 0:3])
        
        # Environmental conditions (3:7)
        env_features = observations[:, 3:7]
        
        # Time and scheduling (7:12)
        time_features = self.time_encoder(observations[:, 7:12])
        
        # Household members (12:28)
        people_features = self.people_encoder(observations[:, 12:28])
        
        # Appliances (28:34)
        appliance_features = self.appliance_encoder(observations[:, 28:34])
        
        # Vacation planning (34:35)
        vacation_features = observations[:, 34:35]
        
        # Concatenate all features
        combined_features = torch.cat([
            temp_features, time_features, people_features, 
            appliance_features, env_features, vacation_features
        ], dim=1)
        
        # Fusion network
        fused_features = self.fusion_net(combined_features)
        
        # Also use the main feature network as backup
        main_features = self.feature_net(observations)
        
        # Combine both approaches
        final_features = (fused_features + main_features) / 2.0
        
        return final_features


class SmartHomePolicy(MultiInputActorCriticPolicy):
    """
    Custom policy for smart home water heating with multi-discrete actions
    """
    
    def __init__(self, *args, **kwargs):
        # Use custom feature extractor
        kwargs['features_extractor_class'] = SmartHomeFeatureExtractor
        kwargs['features_extractor_kwargs'] = {'features_dim': 256}
        
        # Network architecture
        kwargs['net_arch'] = dict(
            pi=[256, 128, 64],  # Policy network
            vf=[256, 128, 64]   # Value network
        )
        
        super().__init__(*args, **kwargs)


class SmartHomePPOAgent:
    """
    Advanced PPO Agent for Smart Home Water Heating Control
    
    Features:
    - Handles 35+ dimensional observation space
    - Multi-discrete action space (heating level + appliance controls)
    - GPU acceleration support
    - Advanced neural network architecture
    - Comprehensive evaluation metrics
    """
    
    def __init__(self, env, config: Optional[Dict[str, Any]] = None):
        self.env = env
        self.config = config or {}
        
        # PPO hyperparameters (optimized for complex environment)
        self.learning_rate = self.config.get('learning_rate', 3e-4)
        self.n_steps = self.config.get('n_steps', 1024)  # Larger rollout buffer
        self.batch_size = self.config.get('batch_size', 128)  # Larger batches
        self.n_epochs = self.config.get('n_epochs', 8)  # More epochs for complex policy
        self.gamma = self.config.get('gamma', 0.995)  # Slightly higher discount
        self.gae_lambda = self.config.get('gae_lambda', 0.95)
        self.clip_range = self.config.get('clip_range', 0.2)
        self.ent_coef = self.config.get('ent_coef', 0.02)  # Higher entropy for exploration
        self.vf_coef = self.config.get('vf_coef', 0.5)
        self.max_grad_norm = self.config.get('max_grad_norm', 0.5)
        
        # Device configuration
        self.device = self.config.get('device', 'auto')
        if self.device == 'auto':
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        print(f"🖥️  Smart Home PPO Agent initialized on {self.device}")
        
        # Initialize PPO agent with enhanced configuration
        self.model = PPO(
            policy=SmartHomePolicy,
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
            max_grad_norm=self.max_grad_norm,
            verbose=1,
            tensorboard_log="./logs/tensorboard/",
            device=self.device,
            policy_kwargs={
                'features_extractor_class': SmartHomeFeatureExtractor,
                'features_extractor_kwargs': {'features_dim': 256},
                'net_arch': dict(pi=[256, 128, 64], vf=[256, 128, 64])
            }
        )
        
        # Move policy to specified device
        if hasattr(self.model, 'policy') and self.device.type == 'cuda':
            try:
                self.model.policy = self.model.policy.to(self.device)
                print(f"✅ Smart Home PPO policy moved to {self.device}")
            except Exception as e:
                print(f"⚠️  Could not move policy to GPU: {e}")
                self.device = torch.device("cpu")
    
    def train(self, total_timesteps: int = 200000):
        """Train the PPO agent with progress tracking"""
        print(f"🚀 Starting Smart Home PPO training for {total_timesteps:,} timesteps...")
        
        # Calculate expected training metrics
        expected_iterations = total_timesteps // self.n_steps
        batches_per_iter = self.n_steps // self.batch_size
        total_batch_updates = expected_iterations * batches_per_iter * self.n_epochs
        
        print(f"   Expected iterations: {expected_iterations}")
        print(f"   Total batch updates: {total_batch_updates:,}")
        
        self.model.learn(total_timesteps=total_timesteps)
        print("✅ Smart Home PPO training completed!")
    
    def save(self, path: str):
        """Save the trained model"""
        self.model.save(path)
        print(f"💾 Smart Home model saved to {path}")
    
    def load(self, path: str):
        """Load a trained model"""
        self.model = PPO.load(path, env=self.env)
        print(f"📂 Smart Home model loaded from {path}")
    
    def predict(self, observation, deterministic: bool = True):
        """Make a prediction with the trained model"""
        action, _ = self.model.predict(observation, deterministic=deterministic)
        return action
    
    def evaluate(self, n_episodes: int = 10, verbose: bool = True) -> Dict[str, float]:
        """
        Comprehensive evaluation of the smart home agent
        """
        if verbose:
            print(f"📊 Evaluating Smart Home PPO agent over {n_episodes} episodes...")
        
        # Tracking variables
        episode_rewards = []
        episode_costs = []
        comfort_violations = []
        appliance_delays = []
        energy_efficiency = []
        
        # Detailed tracking
        shower_satisfaction = []
        appliance_satisfaction = []
        peak_avoidance_score = []
        vacation_efficiency = []
        
        for episode in range(n_episodes):
            obs, _ = self.env.reset()
            episode_reward = 0
            episode_cost = 0
            episode_violations = 0
            episode_delays = 0
            
            # Episode-specific tracking
            shower_events = []
            appliance_events = []
            peak_hours_heating = 0
            vacation_hours = 0
            vacation_heating = 0
            
            done = False
            step_count = 0
            
            while not done:
                action = self.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated
                
                episode_reward += reward
                episode_cost += abs(info.get('energy_cost', 0))
                episode_violations += len([e for e in info.get('shower_events', []) 
                                         if abs(e['actual_temp'] - e['desired_temp']) > 5.0])
                
                # Track shower satisfaction
                for shower in info.get('shower_events', []):
                    temp_diff = abs(shower['actual_temp'] - shower['desired_temp'])
                    satisfaction = max(0, 1 - temp_diff / 10.0)  # 0-1 scale
                    shower_satisfaction.append(satisfaction)
                
                # Track peak hour heating
                if info.get('electricity_price', 0) > 0.20 and action[0] > 0:
                    peak_hours_heating += 1
                
                # Track vacation efficiency
                if info.get('vacation_mode', False):
                    vacation_hours += 1
                    if action[0] > 0:
                        vacation_heating += 1
                
                step_count += 1
            
            episode_rewards.append(episode_reward)
            episode_costs.append(episode_cost)
            comfort_violations.append(episode_violations)
            
            # Calculate efficiency metrics
            if episode_cost > 0:
                efficiency = episode_reward / episode_cost
                energy_efficiency.append(efficiency)
            
            # Peak avoidance score
            if step_count > 0:
                peak_score = 1.0 - (peak_hours_heating / step_count)
                peak_avoidance_score.append(peak_score)
            
            # Vacation efficiency
            if vacation_hours > 0:
                vac_efficiency = 1.0 - (vacation_heating / vacation_hours)
                vacation_efficiency.append(vac_efficiency)
        
        # Calculate comprehensive metrics
        results = {
            # Basic performance
            'mean_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'mean_cost': np.mean(episode_costs),
            'std_cost': np.std(episode_costs),
            'mean_violations': np.mean(comfort_violations),
            'std_violations': np.std(comfort_violations),
            
            # Advanced metrics
            'shower_satisfaction': np.mean(shower_satisfaction) if shower_satisfaction else 0.0,
            'energy_efficiency': np.mean(energy_efficiency) if energy_efficiency else 0.0,
            'peak_avoidance': np.mean(peak_avoidance_score) if peak_avoidance_score else 0.0,
            'vacation_efficiency': np.mean(vacation_efficiency) if vacation_efficiency else 0.0,
            
            # Overall score
            'overall_score': np.mean(episode_rewards) + np.mean(shower_satisfaction) * 10 if shower_satisfaction else np.mean(episode_rewards)
        }
        
        if verbose:
            print(f"   Mean reward: {results['mean_reward']:.3f} ± {results['std_reward']:.3f}")
            print(f"   Mean cost: ${results['mean_cost']:.3f} ± ${results['std_cost']:.3f}")
            print(f"   Comfort violations: {results['mean_violations']:.1f} ± {results['std_violations']:.1f}")
            print(f"   Shower satisfaction: {results['shower_satisfaction']:.3f}")
            print(f"   Energy efficiency: {results['energy_efficiency']:.3f}")
            print(f"   Peak avoidance: {results['peak_avoidance']:.3f}")
            print(f"   Overall score: {results['overall_score']:.3f}")
        
        return results
    
    def analyze_policy(self, n_steps: int = 1000) -> Dict[str, Any]:
        """
        Analyze the learned policy behavior
        """
        print(f"🔍 Analyzing Smart Home PPO policy over {n_steps} steps...")
        
        obs, _ = self.env.reset()
        
        # Tracking variables
        action_distribution = {0: 0, 1: 0, 2: 0, 3: 0}  # Heating levels
        appliance_starts = {'washer': 0, 'dishwasher': 0}
        temperature_maintenance = []
        price_sensitivity = []
        
        for step in range(n_steps):
            action = self.predict(obs, deterministic=False)  # Stochastic for analysis
            
            # Track action distribution
            heating_action = action[0]
            action_distribution[heating_action] += 1
            
            # Track appliance decisions
            if action[1] == 1:
                appliance_starts['washer'] += 1
            if action[2] == 1:
                appliance_starts['dishwasher'] += 1
            
            # Execute step
            obs, reward, terminated, truncated, info = self.env.step(action)
            
            # Track temperature maintenance
            temperature_maintenance.append(info.get('avg_tank_temp', 0))
            
            # Track price sensitivity
            price = info.get('electricity_price', 0)
            price_sensitivity.append((price, heating_action))
            
            if terminated or truncated:
                obs, _ = self.env.reset()
        
        # Analyze price sensitivity
        low_price_actions = [action for price, action in price_sensitivity if price < 0.12]
        high_price_actions = [action for price, action in price_sensitivity if price > 0.20]
        
        analysis = {
            'action_distribution': {k: v/n_steps for k, v in action_distribution.items()},
            'appliance_start_rate': {k: v/n_steps for k, v in appliance_starts.items()},
            'avg_temperature': np.mean(temperature_maintenance),
            'temp_stability': np.std(temperature_maintenance),
            'low_price_heating': np.mean(low_price_actions) if low_price_actions else 0,
            'high_price_heating': np.mean(high_price_actions) if high_price_actions else 0,
            'price_sensitivity': (np.mean(low_price_actions) - np.mean(high_price_actions)) if low_price_actions and high_price_actions else 0
        }
        
        print(f"   Action distribution: {analysis['action_distribution']}")
        print(f"   Average temperature: {analysis['avg_temperature']:.1f}°C")
        print(f"   Temperature stability: {analysis['temp_stability']:.2f}°C")
        print(f"   Price sensitivity: {analysis['price_sensitivity']:.2f}")
        
        return analysis
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the model architecture"""
        total_params = sum(p.numel() for p in self.model.policy.parameters())
        trainable_params = sum(p.numel() for p in self.model.policy.parameters() if p.requires_grad)
        
        return {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'observation_space': self.env.observation_space.shape,
            'action_space': self.env.action_space.nvec.tolist(),
            'device': str(self.device),
            'policy_class': self.model.policy.__class__.__name__,
            'feature_extractor': 'SmartHomeFeatureExtractor'
        }