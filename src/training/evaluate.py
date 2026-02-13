#!/usr/bin/env python3
"""
Evaluation script for trained PPO water heater agent
"""

import os
import yaml
import argparse
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

from src.environment import WaterHeaterEnv
from src.agent import PPOWaterHeaterAgent
from src.utils.logger import setup_logger
from src.utils.config import load_config


def plot_episode_results(episode_data, save_path):
    """Plot temperature, actions, and costs over time"""
    fig, axes = plt.subplots(4, 1, figsize=(12, 10))
    
    timesteps = range(len(episode_data['temperatures']))
    
    # Temperature plot
    axes[0].plot(timesteps, episode_data['temperatures'], 'b-', label='Temperature')
    axes[0].axhline(y=40, color='r', linestyle='--', label='Min Comfort Temp')
    axes[0].axhline(y=80, color='r', linestyle='--', label='Max Temp')
    axes[0].set_ylabel('Temperature (°C)')
    axes[0].set_title('Water Heater Temperature Control')
    axes[0].legend()
    axes[0].grid(True)
    
    # Actions plot
    axes[1].plot(timesteps, episode_data['actions'], 'g-', linewidth=2)
    axes[1].set_ylabel('Heater Action (0=Off, 1=On)')
    axes[1].set_title('Heating Actions')
    axes[1].set_ylim(-0.1, 1.1)
    axes[1].grid(True)
    
    # Electricity prices
    axes[2].plot(timesteps, episode_data['prices'], 'orange', label='Electricity Price')
    axes[2].set_ylabel('Price ($/kWh)')
    axes[2].set_title('Electricity Pricing')
    axes[2].legend()
    axes[2].grid(True)
    
    # Demand forecast
    axes[3].plot(timesteps, episode_data['demands'], 'purple', label='Hot Water Demand')
    axes[3].set_ylabel('Demand (L/h)')
    axes[3].set_xlabel('Time (hours)')
    axes[3].set_title('Hot Water Demand Forecast')
    axes[3].legend()
    axes[3].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def run_detailed_evaluation(agent, env, n_episodes=5):
    """Run detailed evaluation with data collection"""
    results = {
        'episodes': [],
        'summary': {}
    }
    
    total_rewards = []
    total_costs = []
    comfort_violations = []
    
    for episode in range(n_episodes):
        print(f"Running evaluation episode {episode + 1}/{n_episodes}")
        
        obs, _ = env.reset()
        episode_data = {
            'temperatures': [],
            'actions': [],
            'rewards': [],
            'prices': [],
            'demands': [],
            'costs': []
        }
        
        episode_reward = 0
        episode_cost = 0
        episode_violations = 0
        done = False
        
        while not done:
            action = agent.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # Collect data
            episode_data['temperatures'].append(info['temperature'])
            episode_data['actions'].append(action)
            episode_data['rewards'].append(reward)
            episode_data['prices'].append(info['electricity_price'])
            episode_data['demands'].append(info['demand'])
            episode_data['costs'].append(info['energy_cost'])
            
            episode_reward += reward
            episode_cost += info['energy_cost']
            if info['temperature'] < env.min_temp:
                episode_violations += 1
        
        total_rewards.append(episode_reward)
        total_costs.append(episode_cost)
        comfort_violations.append(episode_violations)
        
        results['episodes'].append({
            'episode': episode,
            'total_reward': episode_reward,
            'total_cost': episode_cost,
            'comfort_violations': episode_violations,
            'data': episode_data
        })
    
    # Calculate summary statistics
    results['summary'] = {
        'mean_reward': float(np.mean(total_rewards)),
        'std_reward': float(np.std(total_rewards)),
        'mean_cost': float(np.mean(total_costs)),
        'std_cost': float(np.std(total_costs)),
        'mean_violations': float(np.mean(comfort_violations)),
        'std_violations': float(np.std(comfort_violations)),
        'total_episodes': n_episodes
    }
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Evaluate trained PPO water heater agent')
    parser.add_argument('--model-path', type=str, required=True,
                       help='Path to trained model')
    parser.add_argument('--config', type=str, default='config/training_config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--episodes', type=int, default=5,
                       help='Number of evaluation episodes')
    parser.add_argument('--output-dir', type=str, default='evaluation_results/',
                       help='Directory to save evaluation results')
    
    args = parser.parse_args()
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, f"eval_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)
    
    # Setup logging
    logger = setup_logger('evaluation', f"{output_dir}/evaluation.log")
    logger.info("Starting PPO agent evaluation")
    
    # Load configuration
    config = load_config(args.config)
    
    # Create environment
    env_config = config.get('environment', {})
    env = WaterHeaterEnv(env_config)
    logger.info(f"Environment created with config: {env_config}")
    
    # Create and load agent
    agent_config = config.get('agent', {})
    agent = PPOWaterHeaterAgent(env, agent_config)
    agent.load(args.model_path)
    logger.info(f"Agent loaded from {args.model_path}")
    
    # Run detailed evaluation
    logger.info(f"Running detailed evaluation for {args.episodes} episodes")
    results = run_detailed_evaluation(agent, env, args.episodes)
    
    # Save results
    results_path = os.path.join(output_dir, "detailed_results.yaml")
    with open(results_path, 'w') as f:
        # Remove episode data for summary save (too large)
        summary_results = {
            'summary': results['summary'],
            'config': config,
            'model_path': args.model_path
        }
        yaml.dump(summary_results, f)
    
    logger.info(f"Evaluation results saved to {results_path}")
    logger.info(f"Summary: {results['summary']}")
    
    # Plot results for first episode
    if results['episodes']:
        plot_path = os.path.join(output_dir, "episode_analysis.png")
        plot_episode_results(results['episodes'][0]['data'], plot_path)
        logger.info(f"Episode analysis plot saved to {plot_path}")
    
    print("\nEvaluation Summary:")
    print(f"Mean Reward: {results['summary']['mean_reward']:.2f} ± {results['summary']['std_reward']:.2f}")
    print(f"Mean Cost: ${results['summary']['mean_cost']:.2f} ± ${results['summary']['std_cost']:.2f}")
    print(f"Mean Comfort Violations: {results['summary']['mean_violations']:.1f} ± {results['summary']['std_violations']:.1f}")


if __name__ == "__main__":
    main()