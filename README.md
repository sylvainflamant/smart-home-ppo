# 🏠 Smart Home Water Heater - Reinforcement Learning Optimization

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7+-red.svg)](https://pytorch.org/)
[![Stable-Baselines3](https://img.shields.io/badge/SB3-2.7+-green.svg)](https://stable-baselines3.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A reinforcement learning system for intelligent water heater control using **Proximal Policy Optimization (PPO)**. The system optimizes energy costs while maintaining comfort for a 4-person household with smart appliance scheduling.

## 🎯 Key Features

- **Smart Temperature Control**: 10-layer stratified tank model with realistic thermal dynamics
- **Appliance Scheduling**: Intelligent delay control for washer and dishwasher
- **Vacation Mode**: Automatic energy savings with pre-return heating
- **Cost Optimization**: Time-of-use electricity pricing awareness
- **Comfort Maintenance**: Ensures adequate hot water for showers and appliances

## 📊 Performance Metrics

The trained model achieves:
- **~33% daily cost savings** compared to non-smart baseline
- **Projected annual savings**: ~$520/year
- **Cold shower rate**: <1%
- **Optimal appliance timing**: >25%

## 🏗️ Project Structure

```
smart-home-rl/
├── src/
│   ├── environment/
│   │   └── smart_home_water_env.py    # Main simulation environment
│   ├── agent/
│   │   └── smart_home_ppo_agent.py    # PPO agent implementation
│   ├── training/
│   │   └── evaluate.py                # Evaluation utilities
│   └── utils/
│       ├── config.py                  # Configuration management
│       └── logger.py                  # Logging utilities
├── config/
│   └── training_config.yaml           # Training configurations
├── models/                            # Trained models
├── logs/                              # Training logs
├── train_delay_control.py             # Main training script
├── train_smart_home_ppo.py            # Alternative training script
└── demo.py                            # Demo script
```

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/smart-home-rl.git
cd smart-home-rl

# Install dependencies
pip install -r requirements.txt
```

### Training

```bash
# Train for 1000 iterations with pretrained model
python train_delay_control.py 1000 models/pretrained_model_V1.11.zip 54 25

# Parameters:
#   1000 - Number of training iterations
#   models/pretrained_model_V1.11.zip - Pretrained model path
#   54 - Non-smart normal temperature threshold (°C)
#   25 - Non-smart vacation temperature threshold (°C)
```

### Quick Test

```bash
# Run 10 iterations to verify setup
python train_delay_control.py 10 models/pretrained_model_V1.11.zip 54 25
```

## 🏠 Environment Details

### State Space (35 dimensions)
- **Tank Temperatures**: 10-layer stratified thermal model
- **Time Features**: Hour of day, day of week, day of year
- **Household State**: 4 people with shower history
- **Appliance State**: Washer/dishwasher loaded status
- **Vacation Mode**: Status and hours until return
- **Environmental**: Ambient temperature, inlet water temperature

### Action Space (Multi-discrete)
- **Heating Level**: 0-4 (Off to Maximum)
- **Washer Delay**: 0-12 hours
- **Dishwasher Delay**: 0-12 hours

### Reward Components
1. **Energy Cost**: Minimize electricity usage
2. **Comfort**: Maintain adequate shower temperatures
3. **Efficiency**: Keep tank in optimal temperature range (47-57°C daytime, 43-53°C nighttime)
4. **Appliance Performance**: Ensure hot water for washer/dishwasher
5. **Scheduling**: Reward off-peak usage, penalize peak usage
6. **Vacation**: Efficient pre-heating before return

## 📈 Training Output

The training script provides detailed metrics including:

```
COMPARISON: NON-SMART vs SMART
                                    NON-SMART        SMART
TANK TEMPERATURES:
  Avg Top Temperature:              59.4°C          55.4°C
  Avg Tank Temp (Non-Vacation):     52.7°C          49.0°C
ELECTRICAL COST:
  Avg Cost/Day (Non-Vacation):  $   4.37       $   2.94
SHOWER COMFORT:
  Cold Shower %:                     0.0%           0.3%
  Worst Avg Cold Temp Diff:          0.0°C          1.2°C
WASHER PERFORMANCE:
  Cold Start %:                      3.1%          48.4%
  Worst Avg Cold Temp Diff:          2.2°C          7.9°C
COST SAVINGS:
  Daily Savings:                              $1.43 (+32.7%)
  Projected Annual Savings:                   $521
```

## 🔧 Configuration

Key parameters in the reward function:
- **Temperature Ranges**: 47-57°C (daytime), 43-53°C (nighttime)
- **Safety Threshold**: 76°C maximum temperature
- **Appliance Cold Threshold**: 52°C
- **Appliance Cooldown Period**: 2-8 AM

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Stable-Baselines3** for PPO implementation
- **PyTorch** for neural network framework
- **OpenAI Gym** for environment interface
