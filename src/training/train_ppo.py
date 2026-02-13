#!/usr/bin/env python3
"""
Training script for PPO water heater agent
"""

import os
import yaml
import argparse
from datetime import datetime
import gymnasium as gym

from src.environment import WaterHeaterEnv
from src.agent import PPOWaterHeaterAgent
from src.utils.logger import setup_logger
from src.utils.config import load_config


def main():
    parser = argparse.ArgumentParser(description='Train PPO agent for water heater control')
    parser.add_argument('--config', type=str, default='config/training_config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--timesteps', type=int, default=100000,
                       help='Total training timesteps')
    parser.add_argument('--save-path', type=str, default='models/',
                       help='Directory to save trained models')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Setup logging
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = f"logs/training_{timestamp}"
    os.makedirs(log_dir, exist_ok=True)
    logger = setup_logger('training', f"{log_dir}/training.log")
    
    logger.info("Starting PPO training for water heater control")
    logger.info(f"Configuration: {config}")
    
    # Create environment
    env_config = config.get('environment', {})
    env = WaterHeaterEnv(env_config)
    logger.info(f"Environment created with config: {env_config}")
    
    # Create agent
    agent_config = config.get('agent', {})
    agent = PPOWaterHeaterAgent(env, agent_config)
    logger.info(f"PPO agent created with config: {agent_config}")
    
    # Train the agent
    try:
        agent.train(total_timesteps=args.timesteps)
        logger.info("Training completed successfully")
        
        # Save the trained model
        os.makedirs(args.save_path, exist_ok=True)
        model_path = os.path.join(args.save_path, f"ppo_water_heater_{timestamp}")
        agent.save(model_path)
        logger.info(f"Model saved to {model_path}")
        
        # Evaluate the trained agent
        logger.info("Evaluating trained agent...")
        eval_results = agent.evaluate(n_episodes=10)
        logger.info(f"Evaluation results: {eval_results}")
        
        # Save evaluation results
        eval_path = os.path.join(log_dir, "evaluation_results.yaml")
        with open(eval_path, 'w') as f:
            yaml.dump(eval_results, f)
        logger.info(f"Evaluation results saved to {eval_path}")
        
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        raise
    
    logger.info("Training script completed")


if __name__ == "__main__":
    main()