"""
Parameterized Training Script with Delay-Based Control
Usage: python train_delay_control.py <pretrained_model_path> <learning_rate> <thr_normal> <thr_vacation> <num_iterations> <short_report> <long_report>
Example: python train_delay_control.py models/pretrained_model_V1.9.zip 0.0003 54 25 100 10 50
         python train_delay_control.py None 0.0003 54 25 100 10 50

NEW DELAY-BASED ACTION SPACE:
- Action space: MultiDiscrete([5, 8, 8])
- Heating: 0-4 (off, 1250W, 2500W, 3750W, 5000W)
- Washer delay: 0-7 (maps to 0-7 hours, penalty for >= 6h)
- Dishwasher delay: 0-7 (maps to 0-7 hours, penalty for >= 6h)

METRICS CHANGES:
- Washer delay action %: Percentage of times delay > 0 (scheduled start)
- Dishwasher delay action %: Percentage of times delay > 0 (scheduled start)
- Avg washer delay: Average delay hours when delay > 0
- Avg dishwasher delay: Average delay hours when delay > 0

Uses correct metrics from IMPORTANT_METRICS.md:
- Cold shower: actual_temp < desired_temp
- Cold washer start: water_temp < 54°C (optimum)
- Cold dishwasher start: water_temp < 49°C (optimum)
- All metrics on non-vacation days only (except min vacation temp)
- Missed %: (1 - starts / loads) * 100
- Loads counted via load_transition flags (not daily flags)
"""

import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import sys
import argparse
sys.path.insert(0, 'src')

# Force CPU-only mode for stable training
import torch
torch.cuda.is_available = lambda: False

from environment.smart_home_water_env import SmartHomeWaterHeaterEnv
from stable_baselines3 import PPO
from stable_baselines3.ppo import MlpPolicy
from stable_baselines3.common.callbacks import BaseCallback
from datetime import datetime
import json
import numpy as np
import csv


def get_nonsmart_heating_action(tank_temp, is_vacation, vacation_duration, thr_normal=50.0, thr_vacation=20.0):
    """
    Determine heating action for non-smart baseline system.
    Uses simple threshold-based control without any optimization.
    
    Assumes user forgets to set vacation mode 50% of the time for vacations < 5 days.
    
    Args:
        tank_temp: Current average tank temperature (°C)
        is_vacation: Boolean indicating if currently on vacation
        vacation_duration: Duration of current vacation in days
        thr_normal: Normal operation threshold (°C)
        thr_vacation: Vacation mode threshold (°C) for all vacations
        
    Returns:
        heating_action: 0-4 (heating level)
    """
    # Determine which threshold to use
    if is_vacation:
        # For short vacations (< 5 days), user forgets to set vacation mode 50% of the time
        if vacation_duration < 5:
            # 50% chance user forgets and uses normal threshold
            if np.random.random() < 0.5:
                threshold = thr_normal
            else:
                threshold = thr_vacation
        else:
            # For longer vacations, user always remembers to set vacation mode
            threshold = thr_vacation
    else:
        threshold = thr_normal
    
    # Calculate temperature deficit
    temp_deficit = threshold - tank_temp
    
    # Determine heating level based on deficit
    if temp_deficit >= 28:
        return 4  # 4000W - Very cold
    elif temp_deficit >= 15:
        return 3  # 3000W - Cold
    elif temp_deficit >= 7:
        return 2  # 2000W - Cool
    elif temp_deficit >= 0:
        return 1  # 1000W - Slightly below threshold
    else:
        return 0  # Off - Above threshold


class NonSmartTank:
    """
    Parallel tank simulation for non-smart baseline comparison.
    Uses same physics as smart system but with threshold-based heating control.
    Appliances start immediately (no delays).
    """
    
    def __init__(self, initial_temp=45.0, thr_normal=50.0, thr_vacation=20.0):
        # Tank parameters (same as smart system)
        self.tank_layers = 10
        self.tank_capacity = 200  # liters
        self.layer_volume = self.tank_capacity / self.tank_layers  # 20L per layer
        self.water_density = 1000  # kg/m³
        self.c_water = 4186  # J/(kg·K)
        self.heating_efficiency = 0.95
        self.dt = 0.1  # 6 minutes (0.1 hours) per substep
        self.substeps = 10  # 10 substeps per hour
        self.min_safe_temp = 2.0
        self.max_temp = 90.0
        self.thermal_conductivity = 0.6  # W/(m·K)
        
        # Non-smart thresholds
        self.thr_normal = thr_normal
        self.thr_vacation = thr_vacation
        
        # Initialize layer temperatures
        self.layer_temps = np.full(self.tank_layers, initial_temp, dtype=np.float64)
        
        # Appliance state (non-smart: immediate start)
        self.washer_loaded = False
        self.dishwasher_loaded = False
        
    def reset(self, initial_temp=45.0):
        """Reset tank to initial state"""
        self.layer_temps = np.full(self.tank_layers, initial_temp, dtype=np.float64)
        self.washer_loaded = False
        self.dishwasher_loaded = False
        
    def get_top_temp(self):
        """Get top layer temperature (for showers/appliances)"""
        return float(np.mean(self.layer_temps[-2:]))
    
    def get_bottom_temp(self):
        """Get bottom layer temperature"""
        return float(np.mean(self.layer_temps[:2]))
    
    def get_avg_temp(self):
        """Get average tank temperature"""
        return float(np.mean(self.layer_temps))
    
    def simulate_thermal_dynamics(self, heating_action, ambient_temp):
        """
        Simulate thermal dynamics with correct algorithm order:
        1. Heating (if active) - exponential distribution
        2. Buoyancy + Convection - mix unstable stratification
        3. Conduction - bidirectional heat transfer between layers
        4. Heat Loss - thermal leakage to ambient
        """
        
        # Run 10 substeps (6 minutes each = 1 hour total)
        for substep in range(self.substeps):
            # INTRA-SUBSTEP SAFETY CHECK: Stop heating if any layer exceeds 95°C
            if heating_action > 0 and np.max(self.layer_temps) > 95.0:
                heating_action = 0
            
            # 1. HEATING: Distribute energy to layers (if heating_action > 0)
            if heating_action > 0:
                power_levels = [0, 1000, 2000, 3000, 4000]
                heating_power = power_levels[heating_action] * self.heating_efficiency
                energy_added = heating_power * self.dt * 3600
                # Exponential decay distribution: k * 1.3^-(x+1), k = 0.32346
                distribution = [0.248818, 0.191398, 0.147230, 0.113254, 0.087118, 
                               0.067014, 0.051549, 0.039653, 0.030502, 0.023463]
                layer_mass = self.layer_volume * self.water_density / 1000
                
                for i in range(min(self.tank_layers, len(distribution))):
                    temp_increase = (energy_added * distribution[i]) / (layer_mass * self.c_water)
                    self.layer_temps[i] += temp_increase
            
            # 2. BUOYANCY + CONVECTION: Mix unstable stratification
            buoyancy_mixing_rate = 2.0  # per hour
            convection_rate = 1.5  # per hour
            
            # Buoyancy mixing (only check adjacent temperatures, loop i=0 to 8)
            for i in range(self.tank_layers - 1):  # i = 0 to 8
                if self.layer_temps[i] > self.layer_temps[i + 1]:
                    temp_diff = self.layer_temps[i] - self.layer_temps[i + 1]
                    mixing_fraction = buoyancy_mixing_rate * self.dt * min(1.0, temp_diff / 2.5)
                    
                    avg_temp = (self.layer_temps[i] + self.layer_temps[i + 1]) / 2.0
                    self.layer_temps[i] = self.layer_temps[i] * (1 - mixing_fraction) + avg_temp * mixing_fraction
                    self.layer_temps[i + 1] = self.layer_temps[i + 1] * (1 - mixing_fraction) + avg_temp * mixing_fraction
            
            # Convection currents (only check adjacent temperatures, loop i=0 to 8)
            for i in range(self.tank_layers - 1):  # i = 0 to 8
                if self.layer_temps[i] > self.layer_temps[i + 1]:
                    temp_diff = self.layer_temps[i] - self.layer_temps[i + 1]
                    heat_transfer_fraction = convection_rate * self.dt * min(1.0, temp_diff / 2.5)
                    temp_to_transfer = self.layer_temps[i] * heat_transfer_fraction
                    
                    self.layer_temps[i] -= temp_to_transfer * 0.96
                    self.layer_temps[i + 1] += temp_to_transfer * 0.96
            
            # 3. CONDUCTION: Heat transfer between adjacent layers (BIDIRECTIONAL)
            for i in range(self.tank_layers - 1):
                temp_diff = self.layer_temps[i + 1] - self.layer_temps[i]
                conduction_rate = 2.0  # per hour
                heat_transfer_fraction = conduction_rate * self.dt  # 2.0 * 0.1 = 0.2 per substep
                
                temp_change = heat_transfer_fraction * temp_diff
                
                self.layer_temps[i] += temp_change
                self.layer_temps[i + 1] -= temp_change
            
            # 4. HEAT LOSS: Thermal leakage to ambient
            heat_loss_coefficient = 0.75  # W/(m²·°C)
            total_surface_area = 3.85  # m² (total tank surface area)
            surface_area_per_layer = total_surface_area / self.tank_layers  # 0.385 m² per layer
            
            for i in range(self.tank_layers):
                temp_diff = self.layer_temps[i] - ambient_temp
                heat_loss_watts = heat_loss_coefficient * surface_area_per_layer * temp_diff
                heat_loss_joules = heat_loss_watts * self.dt * 3600
                layer_mass = self.layer_volume * self.water_density / 1000
                temp_drop = heat_loss_joules / (layer_mass * self.c_water)
                self.layer_temps[i] -= temp_drop
        
        # No temperature clipping - allow unlimited heating/cooling for physics accuracy
    
    def simulate_water_usage(self, usage_liters, inlet_temp):
        """
        Simulate hot water usage with proper water cascade.
        When water is drawn from the top:
        1. Complete layers cascade up (shift all layers)
        2. Partial layer causes mixing of all layers
        
        Example: Drawing 30L (1.5 layers) from [60,58,56,54,52,50,48,46,44,42]:
        - First 20L: Complete cascade → [10,60,58,56,54,52,50,48,46,44]
        - Next 10L: Partial mixing (0.5) → [10,35,59,57,55,53,51,49,47,45]
        """
        if usage_liters <= 0:
            return
        
        # Calculate layers affected
        layers_affected = min(usage_liters / self.layer_volume, self.tank_layers)
        complete_layers = int(layers_affected)
        partial_layer = layers_affected - complete_layers
        
        # Step 1: Handle complete layers (full cascades)
        for _ in range(complete_layers):
            # Cascade all layers up by one position
            for j in range(self.tank_layers - 1, 0, -1):
                self.layer_temps[j] = self.layer_temps[j - 1]
            # Fill bottom layer with inlet water
            self.layer_temps[0] = inlet_temp
        
        # Step 2: Handle partial layer (mixing)
        if partial_layer > 0:
            old_temps = self.layer_temps.copy()
            for i in range(self.tank_layers):
                if i == 0:
                    # Bottom layer: mix with inlet water
                    self.layer_temps[0] = (
                        old_temps[0] * (1 - partial_layer) +
                        inlet_temp * partial_layer
                    )
                else:
                    # Other layers: mix with layer below
                    self.layer_temps[i] = (
                        old_temps[i] * (1 - partial_layer) +
                        old_temps[i - 1] * partial_layer
                    )
    
    def step(self, is_vacation, vacation_duration, ambient_temp, inlet_temp,
             shower_usage, washer_load_transition, dishwasher_load_transition,
             electricity_price, hour_of_day):
        """
        Execute one timestep for non-smart tank.
        Returns metrics for this step.
        """
        # Get heating action based on threshold control
        avg_temp = self.get_avg_temp()
        heating_action = get_nonsmart_heating_action(avg_temp, is_vacation, vacation_duration, 
                                                      self.thr_normal, self.thr_vacation)
        
        # Apply thermal dynamics
        self.simulate_thermal_dynamics(heating_action, ambient_temp)
        
        # Track shower water temperature BEFORE shower water usage
        shower_water_temp = self.get_top_temp()
        
        # Apply shower water usage (same as smart system)
        if shower_usage > 0:
            self.simulate_water_usage(shower_usage, inlet_temp)
        
        # Non-smart appliances: start immediately when loaded
        washer_started = False
        dishwasher_started = False
        washer_water_temp = 0.0
        dishwasher_water_temp = 0.0
        
        if not is_vacation:
            # Washer: immediate start on load
            if washer_load_transition:
                self.washer_loaded = True
            
            if self.washer_loaded:
                washer_started = True
                washer_water_temp = self.get_top_temp()
                self.simulate_water_usage(50, inlet_temp)  # 50L for washer
                self.washer_loaded = False
            
            # Dishwasher: immediate start on load
            if dishwasher_load_transition:
                self.dishwasher_loaded = True
            
            if self.dishwasher_loaded:
                dishwasher_started = True
                dishwasher_water_temp = self.get_top_temp()
                self.simulate_water_usage(15, inlet_temp)  # 15L for dishwasher
                self.dishwasher_loaded = False
        
        # Calculate energy cost
        # The step() method simulates 1 hour (10 substeps × 0.1 hours each)
        # So cost should be for 1 hour of heating
        power_levels = [0, 1000, 2000, 3000, 4000]
        power_watts = power_levels[heating_action]
        energy_kwh = power_watts / 1000.0 * 1.0  # 1 hour per step
        hourly_cost = energy_kwh * electricity_price
        
        return {
            'heating_action': heating_action,
            'top_temp': self.get_top_temp(),
            'bottom_temp': self.get_bottom_temp(),
            'avg_temp': self.get_avg_temp(),
            'hourly_cost': hourly_cost,
            'is_offpeak': electricity_price <= 0.24,
            'shower_water_temp': shower_water_temp,
            'washer_started': washer_started,
            'washer_water_temp': washer_water_temp,
            'dishwasher_started': dishwasher_started,
            'dishwasher_water_temp': dishwasher_water_temp,
            'hour_of_day': hour_of_day,
        }


def calculate_learning_rate(base_lr, iteration):
    """
    Calculate effective learning rate based on iteration number.
    
    Schedule:
    - Iterations 0-99:     LR_effective = base_lr / 10
    - Iterations 100-199:  LR_effective = linear interpolation from base_lr/10 to base_lr*2
    - Iterations 200-299:  LR_effective = linear interpolation from base_lr*2 to base_lr
    - Iterations 300+:     LR_effective = base_lr
    
    Args:
        base_lr: Base learning rate passed as parameter
        iteration: Current iteration number (0-indexed)
    
    Returns:
        Effective learning rate for this iteration
    """
    if iteration < 100:
        # Phase 1: Ramp up from base_lr/10
        return base_lr / 10.0
    elif iteration < 200:
        # Phase 2: Linear interpolation from base_lr/10 to base_lr*2
        progress = (iteration - 100) / 100.0  # 0 to 1
        lr_start = base_lr / 10.0
        lr_end = base_lr * 2.0
        return lr_start + (lr_end - lr_start) * progress
    elif iteration < 300:
        # Phase 3: Linear interpolation from base_lr*2 to base_lr
        progress = (iteration - 200) / 100.0  # 0 to 1
        lr_start = base_lr * 2.0
        lr_end = base_lr
        return lr_start + (lr_end - lr_start) * progress
    else:
        # Phase 4: Constant at base_lr
        return base_lr


class ProgressReportCallback(BaseCallback):
    """Custom callback to report comprehensive metrics every N iterations."""
    def __init__(self, num_iterations, short_report_interval=10, long_report_interval=50, steps_per_iteration=168, evaluate_func=None, checkpoint_interval=1000, thr_normal=50.0, thr_vacation=20.0, base_lr=0.0003, verbose=0):
        super().__init__(verbose)
        self.num_iterations = num_iterations
        self.short_report_interval = short_report_interval
        self.long_report_interval = long_report_interval
        self.steps_per_iteration = steps_per_iteration
        self.evaluate_func = evaluate_func
        self.checkpoint_interval = checkpoint_interval
        self.thr_normal = thr_normal
        self.thr_vacation = thr_vacation
        self.base_lr = base_lr  # Store base learning rate for scheduler
        self.iteration = 0
        self.steps_in_iteration = 0
        self.csv_file = None
        self.csv_writer = None
        
        # Accumulate histogram data across all iterations
        self.accumulated_histograms = {
            'shower_person0': [0] * 24,
            'shower_person1': [0] * 24,
            'shower_person2': [0] * 24,
            'shower_person3': [0] * 24,
            'washer_load_transition': [0] * 24,
            'washer_start': [0] * 24,
            'dishwasher_load_transition': [0] * 24,
            'dishwasher_start': [0] * 24,
            'top_temp': [0.0] * 24,
            'heating_action': [0.0] * 24,
            'hour_counts': [0] * 24,
        }
        
        # Accumulate vacation metrics across all iterations
        self.accumulated_vacation_metrics = {
            'vacation_occurrences': 0,
            'tank_temps_at_vacation_start': [],  # Temp at first hour of vacation
            'tank_temps_7h_before_return': [],   # Temp 7 hours before return
            'tank_temps_at_return': [],          # Temp at return
            'tank_temps_at_vacation_start_hour': [],  # NEW: Temp at very first hour of vacation
            'tank_temps_preheating_start': [],   # NEW: Temp at START of preheating (hrs=6)
            'tank_temps_preheating_end': [],     # NEW: Temp at END of preheating (hrs=1)
            'heating_levels_preheating': [],     # NEW: Heating levels during last 6 hours
            'heating_levels_rest_of_vacation': [],  # NEW: Heating levels during rest of vacation
        }
        
        # Accumulate main metrics across report interval
        self.accumulated_main_metrics = None
        self.metrics_count_in_interval = 0
        
        # Long-interval accumulators
        self.long_accumulated_main_metrics = None
        self.long_metrics_count_in_interval = 0
        self.long_accumulated_histograms = {
            'shower_person0': [0] * 24,
            'shower_person1': [0] * 24,
            'shower_person2': [0] * 24,
            'shower_person3': [0] * 24,
            'washer_load_transition': [0] * 24,
            'washer_start': [0] * 24,
            'dishwasher_load_transition': [0] * 24,
            'dishwasher_start': [0] * 24,
            'top_temp': [0.0] * 24,
            'heating_action': [0.0] * 24,
            'hour_counts': [0] * 24,
        }
        self.long_accumulated_vacation_metrics = {
            'vacation_occurrences': 0,
            'tank_temps_at_vacation_start': [],
            'tank_temps_7h_before_return': [],
            'tank_temps_at_return': [],
            'tank_temps_at_vacation_start_hour': [],
            'tank_temps_preheating_start': [],
            'tank_temps_preheating_end': [],
            'heating_levels_preheating': [],
            'heating_levels_rest_of_vacation': [],
        }
        
    def _on_training_start(self) -> None:
        """Initialize CSV file for metrics"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_file = open(f'training_metrics_{self.num_iterations}iter_delay_{timestamp}.csv', 'w', newline='')
        
        fieldnames = [
            'iteration', 'avg_reward_per_episode', 'avg_reward_per_step',
            'reward_energy_weighted', 'reward_comfort_weighted', 'reward_efficiency_weighted',
            'reward_appliances_weighted', 'reward_scheduling_weighted', 'reward_stability_weighted',
            'avg_top_temperature', 'avg_bottom_temperature', 'avg_tank_temperature_non_vacation',
            'min_tank_temperature_vacation', 'avg_electrical_cost_per_day', 'avg_total_daily_cost_all_days',
            'offpeak_cost_percentage', 'peak_cost_percentage', 'avg_external_air_temperature', 'min_external_air_temperature',
            'max_external_air_temperature', 'avg_daily_showers', 'avg_daily_washer_loads',
            'avg_daily_washer_starts', 'avg_daily_dishwasher_loads', 'avg_daily_dishwasher_starts',
            'cold_shower_percentage', 'avg_shower_cold_temp_difference',
            'washer_cold_start_percentage', 'dishwasher_cold_start_percentage', 'washer_missed_percentage', 'dishwasher_missed_percentage',
            'total_showers', 'total_cold_showers', 'total_washer_starts', 'total_dishwasher_starts',
            'heating_0_pct', 'heating_1_pct', 'heating_2_pct', 'heating_3_pct', 'heating_4_pct',
            'washer_delay_action_percentage', 'dishwasher_delay_action_percentage', 'avg_washer_delay_hours',
            'avg_dishwasher_delay_hours', 'simultaneous_start_percentage', 'dishwasher_before_washer_percentage', 'washer_optimal_timing_percentage',
            'dishwasher_optimal_timing_percentage', 'washer_peak_percentage',
            'dishwasher_peak_percentage', 'avg_washer_water_temp', 'avg_washer_cold_temp_difference',
            'avg_dishwasher_water_temp', 'avg_dishwasher_cold_temp_difference',
            'avg_day_of_year', 'min_day_of_year', 'max_day_of_year',
            'vacation_days', 'non_vacation_days', 'total_days',
            'washer_missed_cycles', 'dishwasher_missed_cycles',
            'vacation_occurrences', 'avg_tank_temp_7h_before_return', 'avg_tank_temp_at_return', 'avg_tank_temp_at_vacation_start', 'avg_heating_preheating', 'avg_heating_rest_of_vacation',
            # Non-smart baseline metrics (Phase 2: Full parallel tank)
            'ns_avg_electrical_cost_per_day', 'ns_avg_total_daily_cost_all_days',
            'ns_offpeak_cost_percentage', 'ns_peak_cost_percentage',
            'ns_heating_0_pct', 'ns_heating_1_pct', 'ns_heating_2_pct', 'ns_heating_3_pct', 'ns_heating_4_pct',
            'ns_avg_top_temperature', 'ns_avg_bottom_temperature', 'ns_avg_tank_temperature_non_vacation',
            'ns_min_tank_temperature_vacation',
            'ns_cold_shower_percentage', 'ns_avg_shower_cold_temp_difference',
            'ns_total_showers', 'ns_total_cold_showers',
            'ns_washer_cold_start_percentage', 'ns_avg_washer_water_temp', 'ns_avg_washer_cold_temp_difference',
            'ns_washer_optimal_timing_percentage', 'ns_washer_peak_percentage', 'ns_total_washer_starts',
            'ns_dishwasher_cold_start_percentage', 'ns_avg_dishwasher_water_temp', 'ns_avg_dishwasher_cold_temp_difference',
            'ns_dishwasher_optimal_timing_percentage', 'ns_dishwasher_peak_percentage', 'ns_total_dishwasher_starts',
            'daily_cost_savings', 'daily_cost_savings_pct', 'projected_annual_savings'
        ]
        
        # Add histogram bins for 24 hours
        for hour in range(24):
            fieldnames.extend([
                f'shower_person0_hour{hour:02d}',
                f'shower_person1_hour{hour:02d}',
                f'shower_person2_hour{hour:02d}',
                f'shower_person3_hour{hour:02d}',
                f'washer_load_transition_hour{hour:02d}',
                f'washer_start_hour{hour:02d}',
                f'dishwasher_load_transition_hour{hour:02d}',
                f'dishwasher_start_hour{hour:02d}',
                f'top_temp_hour{hour:02d}',
                f'heating_action_hour{hour:02d}',
            ])
        
        
        self.csv_writer = csv.DictWriter(self.csv_file, fieldnames=fieldnames)
        self.csv_writer.writeheader()
        self.csv_file.flush()
        
    def _on_step(self) -> bool:
        self.steps_in_iteration += 1
        
        if self.steps_in_iteration >= self.steps_per_iteration:
            self.iteration += 1
            self.steps_in_iteration = 0
            
            # Update learning rate based on schedule
            new_lr = calculate_learning_rate(self.base_lr, self.iteration)
            self.model.learning_rate = new_lr
            
            # Collect metrics and histograms EVERY iteration (not just at report intervals)
            env = self.training_env.envs[0]
            while hasattr(env, 'env'):
                env = env.env
            
            num_episodes = 10  # Evaluate 10 episodes per iteration (10 × 7 days = 70 days)
            metrics = self.evaluate_func(self.model, self.training_env.envs[0], num_episodes=num_episodes)
            
            # Accumulate main metrics for report interval
            if self.accumulated_main_metrics is None:
                # Deep copy only numeric values, skip None and non-numeric
                self.accumulated_main_metrics = {}
                for key in metrics:
                    val = metrics[key]
                    if isinstance(val, (int, float)) and not isinstance(val, bool) and val is not None:
                        self.accumulated_main_metrics[key] = val
                    elif isinstance(val, list):
                        self.accumulated_main_metrics[key] = val.copy() if val else []
                    else:
                        self.accumulated_main_metrics[key] = val
            else:
                # Average the metrics across iterations
                for key in metrics:
                    val = metrics[key]
                    if isinstance(val, (int, float)) and not isinstance(val, bool) and val is not None:
                        # For numeric values, accumulate for averaging
                        if key not in self.accumulated_main_metrics or self.accumulated_main_metrics[key] is None:
                            self.accumulated_main_metrics[key] = val
                        elif key.startswith('worst_') or key.startswith('ns_worst_'):
                            # For worst (max) metrics, keep the maximum across iterations
                            self.accumulated_main_metrics[key] = max(self.accumulated_main_metrics[key], val)
                        else:
                            # Keep running average
                            self.accumulated_main_metrics[key] = (
                                self.accumulated_main_metrics[key] * self.metrics_count_in_interval + val
                            ) / (self.metrics_count_in_interval + 1)
                    elif isinstance(val, list) and key in self.accumulated_main_metrics:
                        # For lists (like heating_distribution), just use the latest
                        self.accumulated_main_metrics[key] = val.copy() if val else []
            
            self.metrics_count_in_interval += 1

            # Also accumulate into long-interval metrics
            if self.long_accumulated_main_metrics is None:
                self.long_accumulated_main_metrics = {}
                for key in metrics:
                    val = metrics[key]
                    if isinstance(val, (int, float)) and not isinstance(val, bool) and val is not None:
                        self.long_accumulated_main_metrics[key] = val
                    elif isinstance(val, list):
                        self.long_accumulated_main_metrics[key] = val.copy() if val else []
                    else:
                        self.long_accumulated_main_metrics[key] = val
            else:
                for key in metrics:
                    val = metrics[key]
                    if isinstance(val, (int, float)) and not isinstance(val, bool) and val is not None:
                        if key not in self.long_accumulated_main_metrics or self.long_accumulated_main_metrics[key] is None:
                            self.long_accumulated_main_metrics[key] = val
                        elif key.startswith('worst_') or key.startswith('ns_worst_'):
                            # For worst (max) metrics, keep the maximum across iterations
                            self.long_accumulated_main_metrics[key] = max(self.long_accumulated_main_metrics[key], val)
                        else:
                            self.long_accumulated_main_metrics[key] = (
                                self.long_accumulated_main_metrics[key] * self.long_metrics_count_in_interval + val
                            ) / (self.long_metrics_count_in_interval + 1)
                    elif isinstance(val, list) and key in self.long_accumulated_main_metrics:
                        self.long_accumulated_main_metrics[key] = val.copy() if val else []
            self.long_metrics_count_in_interval += 1
            
            # Accumulate histogram data from this evaluation
            for hour in range(24):
                self.accumulated_histograms['shower_person0'][hour] += metrics['shower_person0_histogram'][hour]
                self.accumulated_histograms['shower_person1'][hour] += metrics['shower_person1_histogram'][hour]
                self.accumulated_histograms['shower_person2'][hour] += metrics['shower_person2_histogram'][hour]
                self.accumulated_histograms['shower_person3'][hour] += metrics['shower_person3_histogram'][hour]
                self.accumulated_histograms['washer_load_transition'][hour] += metrics['washer_load_transition_histogram'][hour]
                self.accumulated_histograms['washer_start'][hour] += metrics['washer_start_histogram'][hour]
                self.accumulated_histograms['dishwasher_load_transition'][hour] += metrics['dishwasher_load_transition_histogram'][hour]
                self.accumulated_histograms['dishwasher_start'][hour] += metrics['dishwasher_start_histogram'][hour]
                self.accumulated_histograms['top_temp'][hour] += metrics['top_temp_histogram'][hour]
                self.accumulated_histograms['heating_action'][hour] += metrics['heating_action_histogram'][hour]
            
            # Also accumulate histograms into long-interval
            for hour in range(24):
                self.long_accumulated_histograms['shower_person0'][hour] += metrics['shower_person0_histogram'][hour]
                self.long_accumulated_histograms['shower_person1'][hour] += metrics['shower_person1_histogram'][hour]
                self.long_accumulated_histograms['shower_person2'][hour] += metrics['shower_person2_histogram'][hour]
                self.long_accumulated_histograms['shower_person3'][hour] += metrics['shower_person3_histogram'][hour]
                self.long_accumulated_histograms['washer_load_transition'][hour] += metrics['washer_load_transition_histogram'][hour]
                self.long_accumulated_histograms['washer_start'][hour] += metrics['washer_start_histogram'][hour]
                self.long_accumulated_histograms['dishwasher_load_transition'][hour] += metrics['dishwasher_load_transition_histogram'][hour]
                self.long_accumulated_histograms['dishwasher_start'][hour] += metrics['dishwasher_start_histogram'][hour]
                self.long_accumulated_histograms['top_temp'][hour] += metrics['top_temp_histogram'][hour]
                self.long_accumulated_histograms['heating_action'][hour] += metrics['heating_action_histogram'][hour]
            
            # Accumulate vacation metrics from this evaluation
            self.accumulated_vacation_metrics['vacation_occurrences'] += metrics['vacation_occurrences']
            self.accumulated_vacation_metrics['tank_temps_7h_before_return'].extend(metrics['tank_temps_7h_before_return'])
            self.accumulated_vacation_metrics['tank_temps_at_return'].extend(metrics['tank_temps_at_return'])
            self.accumulated_vacation_metrics['tank_temps_at_vacation_start_hour'].extend(metrics['tank_temps_at_vacation_start_hour'])
            self.accumulated_vacation_metrics['tank_temps_preheating_start'].extend(metrics['tank_temps_preheating_start'])
            self.accumulated_vacation_metrics['tank_temps_preheating_end'].extend(metrics['tank_temps_preheating_end'])
            self.accumulated_vacation_metrics['heating_levels_preheating'].extend(metrics['heating_levels_preheating'])
            self.accumulated_vacation_metrics['heating_levels_rest_of_vacation'].extend(metrics['heating_levels_rest_of_vacation'])

            # Long-interval vacation metrics accumulation
            self.long_accumulated_vacation_metrics['vacation_occurrences'] += metrics['vacation_occurrences']
            self.long_accumulated_vacation_metrics['tank_temps_7h_before_return'].extend(metrics['tank_temps_7h_before_return'])
            self.long_accumulated_vacation_metrics['tank_temps_at_return'].extend(metrics['tank_temps_at_return'])
            self.long_accumulated_vacation_metrics['tank_temps_at_vacation_start_hour'].extend(metrics['tank_temps_at_vacation_start_hour'])
            self.long_accumulated_vacation_metrics['tank_temps_preheating_start'].extend(metrics['tank_temps_preheating_start'])
            self.long_accumulated_vacation_metrics['tank_temps_preheating_end'].extend(metrics['tank_temps_preheating_end'])
            self.long_accumulated_vacation_metrics['heating_levels_preheating'].extend(metrics['heating_levels_preheating'])
            self.long_accumulated_vacation_metrics['heating_levels_rest_of_vacation'].extend(metrics['heating_levels_rest_of_vacation'])

            
            # Determine if we need to print reports
            is_short_report = (self.iteration % self.short_report_interval == 0)
            is_long_report = (self.iteration % self.long_report_interval == 0)
            
            if not is_short_report and not is_long_report:
                print(f"Iteration {self.iteration:4d}/{self.num_iterations} [OK]", flush=True)
            
            # Short report
            if is_short_report:
                day_of_year = env.day_of_year
                ambient_temp = env.ambient_temp
                short_metrics = self.accumulated_main_metrics
                self._print_full_report(short_metrics, day_of_year, ambient_temp,
                    f"SHORT REPORT (avg over {self.short_report_interval} iter)",
                    self.accumulated_vacation_metrics, self.accumulated_histograms)
                self._write_csv(short_metrics, self.accumulated_vacation_metrics, self.accumulated_histograms)
                self._reset_short_accumulators()
            
            # Long report
            if is_long_report:
                day_of_year = env.day_of_year
                ambient_temp = env.ambient_temp
                long_metrics = self.long_accumulated_main_metrics
                self._print_full_report(long_metrics, day_of_year, ambient_temp,
                    f"LONG REPORT (avg over {self.long_report_interval} iter)",
                    self.long_accumulated_vacation_metrics, self.long_accumulated_histograms)
                self._reset_long_accumulators()
            
            # Save checkpoint every checkpoint_interval iterations
            if self.checkpoint_interval > 0 and self.iteration % self.checkpoint_interval == 0 and self.iteration > 0:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                checkpoint_path = f"models/checkpoint_{self.num_iterations}iter_{self.iteration}_{timestamp}.zip"
                print(f"\n[CHECKPOINT] Saving model at iteration {self.iteration}: {checkpoint_path}")
                self.model.save(checkpoint_path)
                print(f"[OK] Checkpoint saved\n")
        
        return True
    

    def _print_full_report(self, metrics, day_of_year, ambient_temp, report_label, vacation_metrics, histograms):
        """Print a full progress report."""
        # Print comprehensive report - REORGANIZED
        # Section 1: Common metrics (same for both systems)
        # Section 2: Smart system only metrics
        # Section 3: Side-by-side comparison (Non-Smart vs Smart)
        # Section 4: Cost comparison
        
        print(f"\n{'='*120}")
        print(f"{report_label} - ITERATION {self.iteration}/{self.num_iterations}")
        # Calculate and display current effective learning rate
        try:
            current_lr_effective = calculate_learning_rate(self.base_lr, self.iteration)
            print(f"Learning Rate (LR_effective): {current_lr_effective:.2e}")
        except Exception as e:
            print(f"Learning Rate (LR_effective): ERROR - {e}")
        print(f"{'='*120}")
        print(f"Current Training State:")
        print(f"  Day of Year: {day_of_year} (1=Jan1, 182=Jul1, 365=Dec31)")
        print(f"  Current Ambient Temp: {ambient_temp:.1f}°C")
        print(f"  Total Steps: {self.num_timesteps}")
        print()
        
        # ============================================================
        # SECTION 1: COMMON METRICS (Same for both systems)
        # ============================================================
        print(f"{'='*120}")
        print(f"COMMON METRICS (Same environmental conditions for both systems)")
        print(f"{'='*120}")
        print()
        print(f"DAY OF YEAR PROGRESSION:")
        print(f"  Avg Day of Year:                {metrics['avg_day_of_year']:8.1f}")
        print(f"  Min Day of Year:                {metrics['min_day_of_year']:8.0f}")
        print(f"  Max Day of Year:                {metrics['max_day_of_year']:8.0f}")
        print()
        print(f"EXTERNAL TEMPERATURE:")
        print(f"  Avg External Air Temp:          {metrics['avg_external_air_temperature']:8.1f}°C")
        print(f"  Min External Air Temp:          {metrics['min_external_air_temperature']:8.1f}°C")
        print(f"  Max External Air Temp:          {metrics['max_external_air_temperature']:8.1f}°C")
        print()
        print(f"ACTIVITY SCHEDULE (Same for both):")
        print(f"  Avg Daily Showers:              {metrics['avg_daily_showers']:8.2f}")
        print(f"  Avg Daily Washer Loads:         {metrics['avg_daily_washer_loads']:8.2f}")
        print(f"  Avg Daily Dishwasher Loads:     {metrics['avg_daily_dishwasher_loads']:8.2f}")
        print(f"  Vacation Days:                  {metrics['vacation_days']:8.1f}")
        print(f"  Non-Vacation Days:              {metrics['non_vacation_days']:8.1f}")
        print()
        
        # ============================================================
        # SECTION 2: SMART SYSTEM ONLY METRICS
        # ============================================================
        print(f"{'='*120}")
        print(f"SMART SYSTEM ONLY METRICS (RL Model)")
        print(f"{'='*120}")
        print()
        print(f"REWARD METRICS:")
        print(f"  Avg Reward per Episode:         {metrics['avg_reward_per_episode']:8.2f}")
        print(f"  Avg Reward per Step:            {metrics['avg_reward_per_step']:8.4f}")
        print()
        print(f"REWARD COMPONENTS (weighted per step):")
        print(f"  Energy (10.0x):                 {metrics['reward_energy_weighted']:8.4f}")
        print(f"  Comfort (2.0x):                 {metrics['reward_comfort_weighted']:8.4f}")
        print(f"  Efficiency (1.0x):              {metrics['reward_efficiency_weighted']:8.4f}")
        print(f"  Appliances (0.5x):              {metrics['reward_appliances_weighted']:8.4f}")
        print(f"  Scheduling (0.5x):              {metrics['reward_scheduling_weighted']:8.4f}")
        print(f"  Mixing Efficiency (1.0x):       {metrics.get('reward_mixing_efficiency_weighted', 0):8.4f}")
        print(f"  Vacation (2.0x):                {metrics['reward_stability_weighted']:8.4f}")
        print()
        print(f"SMART DELAY ACTIONS:")
        print(f"  Washer Delay Action %:          {metrics['washer_delay_action_percentage']:8.1f}%")
        print(f"  Dishwasher Delay Action %:      {metrics['dishwasher_delay_action_percentage']:8.1f}%")
        print(f"  Avg Washer Delay:               {metrics['avg_washer_delay_hours']:8.1f} hours")
        print(f"  Avg Dishwasher Delay:           {metrics['avg_dishwasher_delay_hours']:8.1f} hours")
        # Handle potential NaN or None values for simultaneous start percentage
        sim_start_pct = metrics.get('simultaneous_start_percentage', 0)
        if sim_start_pct is None or (isinstance(sim_start_pct, float) and np.isnan(sim_start_pct)):
            sim_start_pct = 0
        print(f"  Simultaneous Start %:           {sim_start_pct:8.1f}%")
        dw_before_w_pct = metrics.get('dishwasher_before_washer_percentage', 0)
        if dw_before_w_pct is None or (isinstance(dw_before_w_pct, float) and np.isnan(dw_before_w_pct)):
            dw_before_w_pct = 0
        print(f"  Dishwasher Before Washer %:     {dw_before_w_pct:8.1f}%")
        print()
        print(f"APPLIANCE FAILURES (Smart Only):")
        print(f"  Washer Failed to Start %:       {metrics['washer_missed_percentage']:8.1f}%")
        print(f"  Dishwasher Failed to Start %:   {metrics['dishwasher_missed_percentage']:8.1f}%")
        print()
        print(f"VACATION PREHEATING (Smart Only):")
        print(f"  Vacation Occurrences:           {vacation_metrics['vacation_occurrences']:8.0f}")
        avg_start = np.mean(vacation_metrics['tank_temps_at_vacation_start_hour']) if vacation_metrics['tank_temps_at_vacation_start_hour'] else 0
        avg_preheating_start = np.mean(vacation_metrics['tank_temps_preheating_start']) if vacation_metrics['tank_temps_preheating_start'] else 0
        avg_preheating_end = np.mean(vacation_metrics['tank_temps_preheating_end']) if vacation_metrics['tank_temps_preheating_end'] else 0
        temp_increase = avg_preheating_end - avg_preheating_start
        avg_heating_preheat = np.mean(vacation_metrics['heating_levels_preheating']) if vacation_metrics['heating_levels_preheating'] else 0
        avg_heating_rest = np.mean(vacation_metrics['heating_levels_rest_of_vacation']) if vacation_metrics['heating_levels_rest_of_vacation'] else 0
        print(f"  Avg Top Temp at Vacation Start: {avg_start:8.1f}°C")
        print(f"  Avg Top Temp (Preheating Start): {avg_preheating_start:8.1f}°C")
        print(f"  Avg Top Temp (Preheating End):   {avg_preheating_end:8.1f}°C")
        print(f"  Temperature Increase (Preheating): {temp_increase:8.1f}°C")
        print(f"  Avg Heating Level (Rest):       {avg_heating_rest:8.2f} (0-4 scale)")
        print(f"  Avg Heating Level (Preheating): {avg_heating_preheat:8.2f} (0-4 scale)")
        print()
        
        # ============================================================
        # SECTION 3: SIDE-BY-SIDE COMPARISON (Non-Smart vs Smart)
        # ============================================================
        print(f"{'='*120}")
        print(f"COMPARISON: NON-SMART vs SMART (Parallel Tank Simulation)")
        print(f"{'='*120}")
        print(f"                                        NON-SMART        SMART")
        print(f"                                        ---------        -----")
        print()
        print(f"TANK TEMPERATURES:")
        print(f"  Avg Top Temperature:            {metrics['ns_avg_top_temperature']:8.1f}°C      {metrics['avg_top_temperature']:8.1f}°C")
        print(f"  Avg Tank Temp (Non-Vacation):   {metrics['ns_avg_tank_temperature_non_vacation']:8.1f}°C      {metrics['avg_tank_temperature_non_vacation']:8.1f}°C")
        print(f"  Avg Bottom Temperature:         {metrics['ns_avg_bottom_temperature']:8.1f}°C      {metrics['avg_bottom_temperature']:8.1f}°C")
        print(f"  Min Tank Temp (Vacation):       {metrics['ns_min_tank_temperature_vacation']:8.1f}°C      {metrics['min_tank_temperature_vacation']:8.1f}°C")
        print()
        print(f"ELECTRICAL COST:")
        print(f"  Avg Cost/Day (Non-Vacation):    ${metrics['ns_avg_electrical_cost_per_day']:7.2f}       ${metrics['avg_electrical_cost_per_day']:7.2f}")
        print(f"  Avg Total Daily Cost:           ${metrics['ns_avg_total_daily_cost_all_days']:7.2f}       ${metrics['avg_total_daily_cost_all_days']:7.2f}")
        print(f"  Off-Peak Cost %:                {metrics['ns_offpeak_cost_percentage']:8.1f}%      {metrics['offpeak_cost_percentage']:8.1f}%")
        print(f"  Peak Cost %:                    {metrics['ns_peak_cost_percentage']:8.1f}%      {metrics['peak_cost_percentage']:8.1f}%")
        print()
        print(f"SHOWER COMFORT:")
        print(f"  Cold Shower %:                  {metrics['ns_cold_shower_percentage']:8.1f}%      {metrics['cold_shower_percentage']:8.1f}%")
        print(f"  Avg Cold Temp Diff:             {metrics['ns_avg_shower_cold_temp_difference']:8.1f}°C      {metrics['avg_shower_cold_temp_difference']:8.1f}°C")
        print(f"  Worst Avg Cold Temp Diff:       {metrics['ns_worst_shower_cold_temp_difference']:8.1f}°C      {metrics['worst_shower_cold_temp_difference']:8.1f}°C")
        print()
        print(f"WASHER PERFORMANCE:")
        print(f"  Cold Start %:                   {metrics['ns_washer_cold_start_percentage']:8.1f}%      {metrics['washer_cold_start_percentage']:8.1f}%")
        print(f"  Avg Water Temp:                 {metrics['ns_avg_washer_water_temp']:8.1f}°C      {metrics['avg_washer_water_temp']:8.1f}°C")
        print(f"  Avg Cold Temp Diff:             {metrics['ns_avg_washer_cold_temp_difference']:8.1f}°C      {metrics['avg_washer_cold_temp_difference']:8.1f}°C")
        print(f"  Worst Avg Cold Temp Diff:       {metrics['ns_worst_washer_cold_temp_difference']:8.1f}°C      {metrics['worst_washer_cold_temp_difference']:8.1f}°C")
        print(f"  Optimal Timing %:               {metrics['ns_washer_optimal_timing_percentage']:8.1f}%      {metrics['washer_optimal_timing_percentage']:8.1f}%")
        print(f"  Peak Period %:                  {metrics['ns_washer_peak_percentage']:8.1f}%      {metrics['washer_peak_percentage']:8.1f}%")
        print()
        print(f"DISHWASHER PERFORMANCE:")
        print(f"  Cold Start %:                   {metrics['ns_dishwasher_cold_start_percentage']:8.1f}%      {metrics['dishwasher_cold_start_percentage']:8.1f}%")
        print(f"  Avg Water Temp:                 {metrics['ns_avg_dishwasher_water_temp']:8.1f}°C      {metrics['avg_dishwasher_water_temp']:8.1f}°C")
        print(f"  Avg Cold Temp Diff:             {metrics['ns_avg_dishwasher_cold_temp_difference']:8.1f}°C      {metrics['avg_dishwasher_cold_temp_difference']:8.1f}°C")
        print(f"  Worst Avg Cold Temp Diff:       {metrics['ns_worst_dishwasher_cold_temp_difference']:8.1f}°C      {metrics['worst_dishwasher_cold_temp_difference']:8.1f}°C")
        print(f"  Optimal Timing %:               {metrics['ns_dishwasher_optimal_timing_percentage']:8.1f}%      {metrics['dishwasher_optimal_timing_percentage']:8.1f}%")
        print(f"  Peak Period %:                  {metrics['ns_dishwasher_peak_percentage']:8.1f}%      {metrics['dishwasher_peak_percentage']:8.1f}%")
        print()
        print(f"HEATING DISTRIBUTION (0/1/2/3/4):")
        print(f"  Non-Smart:  {metrics['ns_heating_distribution'][0]:5.1f}% / {metrics['ns_heating_distribution'][1]:5.1f}% / {metrics['ns_heating_distribution'][2]:5.1f}% / {metrics['ns_heating_distribution'][3]:5.1f}% / {metrics['ns_heating_distribution'][4]:5.1f}%")
        print(f"  Smart:      {metrics['heating_distribution'][0]:5.1f}% / {metrics['heating_distribution'][1]:5.1f}% / {metrics['heating_distribution'][2]:5.1f}% / {metrics['heating_distribution'][3]:5.1f}% / {metrics['heating_distribution'][4]:5.1f}%")
        ns_cal = sum(w * metrics['ns_heating_distribution'][w] for w in range(5))
        sm_cal = sum(w * metrics['heating_distribution'][w] for w in range(5))
        cal_ratio = ns_cal / sm_cal if sm_cal > 0 else 0
        print(f"  Ratio of Heating Calories:      {cal_ratio:8.3f}  (NS/Smart)")
        print()
        
        # ============================================================
        # SECTION 4: COST COMPARISON (Side-by-Side)
        # ============================================================
        print(f"{'='*120}")
        print(f"COST SAVINGS SUMMARY")
        print(f"{'='*120}")
        print(f"                                        NON-SMART        SMART          SAVINGS")
        print(f"                                        ---------        -----          -------")
        smart_daily_cost = metrics['avg_total_daily_cost_all_days']
        ns_daily_cost = metrics['ns_avg_total_daily_cost_all_days']
        daily_savings = ns_daily_cost - smart_daily_cost
        savings_pct = (daily_savings / ns_daily_cost * 100) if ns_daily_cost > 0 else 0
        annual_savings = daily_savings * 365
        ns_annual = ns_daily_cost * 365
        smart_annual = smart_daily_cost * 365
        print(f"  Daily Cost:                     ${ns_daily_cost:8.2f}       ${smart_daily_cost:8.2f}       ${daily_savings:+8.2f} ({savings_pct:+.1f}%)")
        print(f"  Projected Annual Cost:          ${ns_annual:8.2f}       ${smart_annual:8.2f}       ${annual_savings:+8.2f}")
        print(f"{'='*120}\n")
        

    def _write_csv(self, metrics, vacation_metrics, histograms):
        """Write metrics to CSV file."""
        # Write to CSV (without histograms - they're accumulated separately)
        csv_row = {
            'iteration': self.iteration,
            'avg_reward_per_episode': metrics['avg_reward_per_episode'],
            'avg_reward_per_step': metrics['avg_reward_per_step'],
            'reward_energy_weighted': metrics['reward_energy_weighted'],
            'reward_comfort_weighted': metrics['reward_comfort_weighted'],
            'reward_efficiency_weighted': metrics['reward_efficiency_weighted'],
            'reward_appliances_weighted': metrics['reward_appliances_weighted'],
            'reward_scheduling_weighted': metrics['reward_scheduling_weighted'],
            'reward_stability_weighted': metrics['reward_stability_weighted'],
            'avg_top_temperature': metrics['avg_top_temperature'],
            'avg_bottom_temperature': metrics['avg_bottom_temperature'],
            'avg_tank_temperature_non_vacation': metrics['avg_tank_temperature_non_vacation'],
            'min_tank_temperature_vacation': metrics['min_tank_temperature_vacation'],
            'avg_electrical_cost_per_day': metrics['avg_electrical_cost_per_day'],
            'avg_total_daily_cost_all_days': metrics['avg_total_daily_cost_all_days'],
            'offpeak_cost_percentage': metrics['offpeak_cost_percentage'],
            'peak_cost_percentage': metrics['peak_cost_percentage'],
            'avg_external_air_temperature': metrics['avg_external_air_temperature'],
            'min_external_air_temperature': metrics['min_external_air_temperature'],
            'max_external_air_temperature': metrics['max_external_air_temperature'],
            'avg_daily_showers': metrics['avg_daily_showers'],
            'avg_daily_washer_loads': metrics['avg_daily_washer_loads'],
            'avg_daily_washer_starts': metrics['avg_daily_washer_starts'],
            'avg_daily_dishwasher_loads': metrics['avg_daily_dishwasher_loads'],
            'avg_daily_dishwasher_starts': metrics['avg_daily_dishwasher_starts'],
            'cold_shower_percentage': metrics['cold_shower_percentage'],
            'avg_shower_cold_temp_difference': metrics['avg_shower_cold_temp_difference'],
            'washer_cold_start_percentage': metrics['washer_cold_start_percentage'],
            'dishwasher_cold_start_percentage': metrics['dishwasher_cold_start_percentage'],
            'washer_missed_percentage': metrics['washer_missed_percentage'],
            'dishwasher_missed_percentage': metrics['dishwasher_missed_percentage'],
            'total_showers': metrics['total_showers'],
            'total_cold_showers': metrics['total_cold_showers'],
            'total_washer_starts': metrics['total_washer_starts'],
            'total_dishwasher_starts': metrics['total_dishwasher_starts'],
            'heating_0_pct': metrics['heating_distribution'][0],
            'heating_1_pct': metrics['heating_distribution'][1],
            'heating_2_pct': metrics['heating_distribution'][2],
            'heating_3_pct': metrics['heating_distribution'][3],
            'heating_4_pct': metrics['heating_distribution'][4],
            'washer_delay_action_percentage': metrics['washer_delay_action_percentage'],
            'dishwasher_delay_action_percentage': metrics['dishwasher_delay_action_percentage'],
            'avg_washer_delay_hours': metrics['avg_washer_delay_hours'],
            'avg_dishwasher_delay_hours': metrics['avg_dishwasher_delay_hours'],
            'simultaneous_start_percentage': metrics['simultaneous_start_percentage'],
            'dishwasher_before_washer_percentage': metrics['dishwasher_before_washer_percentage'],
            'washer_optimal_timing_percentage': metrics['washer_optimal_timing_percentage'],
            'dishwasher_optimal_timing_percentage': metrics['dishwasher_optimal_timing_percentage'],
            'washer_peak_percentage': metrics['washer_peak_percentage'],
            'dishwasher_peak_percentage': metrics['dishwasher_peak_percentage'],
            'avg_washer_water_temp': metrics['avg_washer_water_temp'],
            'avg_washer_cold_temp_difference': metrics['avg_washer_cold_temp_difference'],
            'avg_dishwasher_water_temp': metrics['avg_dishwasher_water_temp'],
            'avg_dishwasher_cold_temp_difference': metrics['avg_dishwasher_cold_temp_difference'],
            'avg_day_of_year': metrics['avg_day_of_year'],
            'min_day_of_year': metrics['min_day_of_year'],
            'max_day_of_year': metrics['max_day_of_year'],
            'vacation_days': metrics['vacation_days'],
            'non_vacation_days': metrics['non_vacation_days'],
            'total_days': metrics['total_days'],
            'washer_missed_cycles': metrics['washer_missed_cycles'],
            'dishwasher_missed_cycles': metrics['dishwasher_missed_cycles'],
            'vacation_occurrences': vacation_metrics['vacation_occurrences'],
            'avg_tank_temp_7h_before_return': np.mean(vacation_metrics['tank_temps_7h_before_return']) if vacation_metrics['tank_temps_7h_before_return'] else 0,
            'avg_tank_temp_at_return': np.mean(vacation_metrics['tank_temps_at_return']) if vacation_metrics['tank_temps_at_return'] else 0,
            'avg_tank_temp_at_vacation_start': np.mean(vacation_metrics['tank_temps_at_vacation_start_hour']) if vacation_metrics['tank_temps_at_vacation_start_hour'] else 0,
            'avg_heating_preheating': np.mean(vacation_metrics['heating_levels_preheating']) if vacation_metrics['heating_levels_preheating'] else 0,
            'avg_heating_rest_of_vacation': np.mean(vacation_metrics['heating_levels_rest_of_vacation']) if vacation_metrics['heating_levels_rest_of_vacation'] else 0,
            # Non-smart baseline metrics (Phase 2: Full parallel tank)
            'ns_avg_electrical_cost_per_day': metrics['ns_avg_electrical_cost_per_day'],
            'ns_avg_total_daily_cost_all_days': metrics['ns_avg_total_daily_cost_all_days'],
            'ns_offpeak_cost_percentage': metrics['ns_offpeak_cost_percentage'],
            'ns_peak_cost_percentage': metrics['ns_peak_cost_percentage'],
            'ns_heating_0_pct': metrics['ns_heating_distribution'][0],
            'ns_heating_1_pct': metrics['ns_heating_distribution'][1],
            'ns_heating_2_pct': metrics['ns_heating_distribution'][2],
            'ns_heating_3_pct': metrics['ns_heating_distribution'][3],
            'ns_heating_4_pct': metrics['ns_heating_distribution'][4],
            # Non-smart temperature metrics
            'ns_avg_top_temperature': metrics['ns_avg_top_temperature'],
            'ns_avg_bottom_temperature': metrics['ns_avg_bottom_temperature'],
            'ns_avg_tank_temperature_non_vacation': metrics['ns_avg_tank_temperature_non_vacation'],
            'ns_min_tank_temperature_vacation': metrics['ns_min_tank_temperature_vacation'],
            # Non-smart comfort metrics
            'ns_cold_shower_percentage': metrics['ns_cold_shower_percentage'],
            'ns_avg_shower_cold_temp_difference': metrics['ns_avg_shower_cold_temp_difference'],
            'ns_total_showers': metrics['ns_total_showers'],
            'ns_total_cold_showers': metrics['ns_total_cold_showers'],
            # Non-smart washer metrics
            'ns_washer_cold_start_percentage': metrics['ns_washer_cold_start_percentage'],
            'ns_avg_washer_water_temp': metrics['ns_avg_washer_water_temp'],
            'ns_avg_washer_cold_temp_difference': metrics['ns_avg_washer_cold_temp_difference'],
            'ns_washer_optimal_timing_percentage': metrics['ns_washer_optimal_timing_percentage'],
            'ns_washer_peak_percentage': metrics['ns_washer_peak_percentage'],
            'ns_total_washer_starts': metrics['ns_total_washer_starts'],
            # Non-smart dishwasher metrics
            'ns_dishwasher_cold_start_percentage': metrics['ns_dishwasher_cold_start_percentage'],
            'ns_avg_dishwasher_water_temp': metrics['ns_avg_dishwasher_water_temp'],
            'ns_avg_dishwasher_cold_temp_difference': metrics['ns_avg_dishwasher_cold_temp_difference'],
            'ns_dishwasher_optimal_timing_percentage': metrics['ns_dishwasher_optimal_timing_percentage'],
            'ns_dishwasher_peak_percentage': metrics['ns_dishwasher_peak_percentage'],
            'ns_total_dishwasher_starts': metrics['ns_total_dishwasher_starts'],
            # Cost savings summary
            'daily_cost_savings': metrics['ns_avg_total_daily_cost_all_days'] - metrics['avg_total_daily_cost_all_days'],
            'daily_cost_savings_pct': ((metrics['ns_avg_total_daily_cost_all_days'] - metrics['avg_total_daily_cost_all_days']) / metrics['ns_avg_total_daily_cost_all_days'] * 100) if metrics['ns_avg_total_daily_cost_all_days'] > 0 else 0,
            'projected_annual_savings': (metrics['ns_avg_total_daily_cost_all_days'] - metrics['avg_total_daily_cost_all_days']) * 365,
        }
        
        # Add ACCUMULATED histogram data to csv_row (not per-iteration data)
        for hour in range(24):
            csv_row[f'shower_person0_hour{hour:02d}'] = histograms['shower_person0'][hour]
            csv_row[f'shower_person1_hour{hour:02d}'] = histograms['shower_person1'][hour]
            csv_row[f'shower_person2_hour{hour:02d}'] = histograms['shower_person2'][hour]
            csv_row[f'shower_person3_hour{hour:02d}'] = histograms['shower_person3'][hour]
            csv_row[f'washer_load_transition_hour{hour:02d}'] = histograms['washer_load_transition'][hour]
            csv_row[f'washer_start_hour{hour:02d}'] = histograms['washer_start'][hour]
            csv_row[f'dishwasher_load_transition_hour{hour:02d}'] = histograms['dishwasher_load_transition'][hour]
            csv_row[f'dishwasher_start_hour{hour:02d}'] = histograms['dishwasher_start'][hour]
            csv_row[f'top_temp_hour{hour:02d}'] = histograms['top_temp'][hour]
            csv_row[f'heating_action_hour{hour:02d}'] = histograms['heating_action'][hour]
        
        self.csv_writer.writerow(csv_row)
        self.csv_file.flush()
        

    def _reset_short_accumulators(self):
        """Reset short-interval accumulators."""
        self.accumulated_main_metrics = None
        self.metrics_count_in_interval = 0
        self.accumulated_histograms = {
            'shower_person0': [0] * 24,
            'shower_person1': [0] * 24,
            'shower_person2': [0] * 24,
            'shower_person3': [0] * 24,
            'washer_load_transition': [0] * 24,
            'washer_start': [0] * 24,
            'dishwasher_load_transition': [0] * 24,
            'dishwasher_start': [0] * 24,
            'top_temp': [0.0] * 24,
            'heating_action': [0.0] * 24,
            'hour_counts': [0] * 24,
        }
        self.accumulated_vacation_metrics = {
            'vacation_occurrences': 0,
            'tank_temps_at_vacation_start': [],
            'tank_temps_7h_before_return': [],
            'tank_temps_at_return': [],
            'tank_temps_at_vacation_start_hour': [],
            'tank_temps_preheating_start': [],
            'tank_temps_preheating_end': [],
            'heating_levels_preheating': [],
            'heating_levels_rest_of_vacation': [],
        }

    def _reset_long_accumulators(self):
        """Reset long-interval accumulators."""
        self.long_accumulated_main_metrics = None
        self.long_metrics_count_in_interval = 0
        self.long_accumulated_histograms = {
            'shower_person0': [0] * 24,
            'shower_person1': [0] * 24,
            'shower_person2': [0] * 24,
            'shower_person3': [0] * 24,
            'washer_load_transition': [0] * 24,
            'washer_start': [0] * 24,
            'dishwasher_load_transition': [0] * 24,
            'dishwasher_start': [0] * 24,
            'top_temp': [0.0] * 24,
            'heating_action': [0.0] * 24,
            'hour_counts': [0] * 24,
        }
        self.long_accumulated_vacation_metrics = {
            'vacation_occurrences': 0,
            'tank_temps_at_vacation_start': [],
            'tank_temps_7h_before_return': [],
            'tank_temps_at_return': [],
            'tank_temps_at_vacation_start_hour': [],
            'tank_temps_preheating_start': [],
            'tank_temps_preheating_end': [],
            'heating_levels_preheating': [],
            'heating_levels_rest_of_vacation': [],
        }

    def _on_training_end(self) -> None:
        """Called at the end of training - write raw accumulated histograms"""
        print("\n" + "="*120)
        print("FINALIZING HISTOGRAMS - Raw accumulated data from all iterations (NO normalization)")
        print("="*120)
        
        # Use raw accumulated histograms without normalization
        raw_histograms = {}
        for key in ['shower_person0', 'shower_person1', 'shower_person2', 'shower_person3',
                    'washer_load_transition', 'washer_start', 'dishwasher_load_transition',
                    'dishwasher_start', 'top_temp', 'heating_action']:
            raw_histograms[key] = self.accumulated_histograms[key]
        
        # Print summary
        print("\nHistogram Summary (raw counts across all iterations):")
        for key in ['shower_person0', 'shower_person1', 'shower_person2', 'shower_person3',
                    'washer_load_transition', 'washer_start', 'dishwasher_load_transition',
                    'dishwasher_start', 'top_temp', 'heating_action']:
            values_str = ', '.join([f'{v:.0f}' for v in raw_histograms[key][:6]])
            print(f"  {key:30s}: [{values_str}]... (first 6 hours)")
        
        print("\n[OK] Histograms finalized (raw counts)")
        print("  Note: Raw histogram values accumulated from all iterations")
        print("  Use CSV file to retrieve raw histogram values")
        
        if self.csv_file:
            self.csv_file.close()


def evaluate_model_comprehensive(model, env, num_episodes=5, thr_normal=50.0, thr_vacation=20.0):
    """
    Comprehensive model evaluation with metrics per IMPORTANT_METRICS.md
    
    Returns raw histogram data (not normalized) for accumulation across all iterations.
    Normalization happens only at the very end of training.
    
    CRITICAL: Do NOT reset the environment between evaluations!
    We want to continue from where we left off to collect data across the full year.
    """
    eval_env = env
    while hasattr(eval_env, 'env'):
        eval_env = eval_env.env
    
    # Get current observation without resetting
    obs = eval_env._get_observation()
    
    metrics = {
        'total_reward': 0,
        'total_steps': 0,
        'reward_components': {
            'energy': [],
            'comfort': [],
            'efficiency': [],
            'appliances': [],
            'scheduling': [],
            'mixing_efficiency': [],
            'vacation': []
        },
        'total_showers': 0,
        'cold_showers': 0,
        'shower_cold_temp_differences': [],
        'worst_shower_cold_temp_difference': 0.0,  # NEW: Track worst avg cold temp diff
        'washer_starts': 0,
        'washer_loads': 0,
        'dishwasher_starts': 0,
        'dishwasher_loads': 0,
        'washer_cold_starts': 0,
        'dishwasher_cold_starts': 0,
        'washer_cold_temp_differences': [],  # NEW: Track cold temp diffs for washer
        'worst_washer_cold_temp_difference': 0.0,  # NEW: Track worst avg cold temp diff
        'dishwasher_cold_temp_differences': [],  # NEW: Track cold temp diffs for dishwasher
        'worst_dishwasher_cold_temp_difference': 0.0,  # NEW: Track worst avg cold temp diff
        'washer_missed_cycles': 0,
        'dishwasher_missed_cycles': 0,
        'washer_delays': [],
        'dishwasher_delays': [],
        'simultaneous_start_days': 0,
        'total_days': 0,
        'washer_starts_optimal': 0,
        'washer_starts_suboptimal': 0,
        'dishwasher_starts_optimal': 0,
        'dishwasher_starts_suboptimal': 0,
        'washer_peak_starts': 0,
        'washer_offpeak_starts': 0,
        'dishwasher_peak_starts': 0,
        'dishwasher_offpeak_starts': 0,
        'washer_cold_water_temps': [],
        'washer_temp_differences': [],
        'dishwasher_cold_water_temps': [],
        'dishwasher_temp_differences': [],
        'action_counts': {
            'heating': [0, 0, 0, 0, 0],
            'washer_delay_actions': 0,  # Count of delay > 0
            'dishwasher_delay_actions': 0,  # Count of delay > 0
            'total_actions': 0
        },
        'top_temps_non_vacation': [],
        'bottom_temps_non_vacation': [],
        'avg_tank_temps_non_vacation': [],
        'vacation_avg_temps': [],
        'vacation_days': 0.0,
        'non_vacation_days': 0.0,
        'hourly_costs_non_vacation': [],
        'hourly_costs_all_days': [],  # For total daily cost including vacation
        'hourly_costs_offpeak_non_vacation': [],
        'hourly_costs_peak_non_vacation': [],
        'external_air_temps_non_vacation': [],
        'days_of_year': [],
        # Vacation metrics
        'vacation_occurrences': 0,
        'tank_temps_at_vacation_start_hour': [],  # NEW: Temp at very first hour of vacation
        'tank_temps_7h_before_return': [],
        'tank_temps_at_return': [],
        'tank_temps_preheating_start': [],  # NEW: Temp at START of preheating (hrs=6)
        'tank_temps_preheating_end': [],    # NEW: Temp at END of preheating (hrs=0)
        'heating_levels_preheating': [],  # NEW: Heating levels during last 6 hours
        'heating_levels_rest_of_vacation': [],  # NEW: Heating levels during rest of vacation
        'last_vacation_preheating_temps': [],  # Track all temps during preheating
        'last_vacation_return_temp': None,  # Track temp at return
        # Raw histograms (NOT normalized - will be accumulated and normalized at end)
        'shower_person0_histogram': [0] * 24,
        'shower_person1_histogram': [0] * 24,
        'shower_person2_histogram': [0] * 24,
        'shower_person3_histogram': [0] * 24,
        'washer_load_transition_histogram': [0] * 24,
        'washer_start_histogram': [0] * 24,
        'dishwasher_load_transition_histogram': [0] * 24,
        'dishwasher_start_histogram': [0] * 24,
        'top_temp_histogram': [0.0] * 24,
        'heating_action_histogram': [0.0] * 24,
        # Non-smart baseline metrics (Phase 2: Full parallel metrics)
        'ns_hourly_costs_non_vacation': [],
        'ns_hourly_costs_all_days': [],
        'ns_hourly_costs_offpeak_non_vacation': [],
        'ns_hourly_costs_peak_non_vacation': [],
        'ns_heating_counts': [0, 0, 0, 0, 0],
        'ns_top_temps_non_vacation': [],
        'ns_bottom_temps_non_vacation': [],
        'ns_avg_tank_temps_non_vacation': [],
        'ns_vacation_avg_temps': [],
        'ns_cold_showers': 0,
        'ns_shower_cold_temp_differences': [],
        'ns_worst_shower_cold_temp_difference': 0.0,  # NEW: Track worst avg cold temp diff
        'ns_washer_cold_starts': 0,
        'ns_dishwasher_cold_starts': 0,
        'ns_washer_cold_temp_differences': [],  # NEW: Track cold temp diffs for washer
        'ns_worst_washer_cold_temp_difference': 0.0,  # NEW: Track worst avg cold temp diff
        'ns_dishwasher_cold_temp_differences': [],  # NEW: Track cold temp diffs for dishwasher
        'ns_worst_dishwasher_cold_temp_difference': 0.0,  # NEW: Track worst avg cold temp diff
        'ns_washer_starts_optimal': 0,
        'ns_washer_starts_suboptimal': 0,
        'ns_dishwasher_starts_optimal': 0,
        'ns_dishwasher_starts_suboptimal': 0,
        'ns_washer_peak_starts': 0,
        'ns_washer_offpeak_starts': 0,
        'ns_dishwasher_peak_starts': 0,
        'ns_dishwasher_offpeak_starts': 0,
        'ns_washer_cold_water_temps': [],
        'ns_washer_temp_differences': [],
        'ns_dishwasher_cold_water_temps': [],
        'ns_dishwasher_temp_differences': [],
    }
    
    # Initialize parallel non-smart tank (same initial temp as smart system)
    ns_tank = NonSmartTank(initial_temp=45.0, thr_normal=thr_normal, thr_vacation=thr_vacation)
    # Sync initial state with smart system's current tank state
    ns_tank.layer_temps = eval_env.layer_temps.copy()
    
    # Non-smart specific tracking
    ns_total_showers = 0
    ns_washer_starts = 0
    ns_dishwasher_starts = 0
    
    total_eval_steps = num_episodes * 168
    
    for step in range(total_eval_steps):
        action, _ = model.predict(obs, deterministic=False)
        obs, reward, terminated, truncated, info = eval_env.step(action)
        
        metrics['total_reward'] += reward
        metrics['total_steps'] += 1
        
        reward_comps = info.get('reward_components', {})
        if reward_comps:
            metrics['reward_components']['energy'].append(reward_comps.get('energy', 0))
            metrics['reward_components']['comfort'].append(reward_comps.get('comfort', 0))
            metrics['reward_components']['efficiency'].append(reward_comps.get('efficiency', 0))
            metrics['reward_components']['appliances'].append(reward_comps.get('appliances', 0))
            metrics['reward_components']['scheduling'].append(reward_comps.get('scheduling', 0))
            metrics['reward_components']['mixing_efficiency'].append(reward_comps.get('mixing_efficiency', 0))
            metrics['reward_components']['vacation'].append(reward_comps.get('vacation', 0))
        
        # Track ACTUAL heating action applied (after vacation control and safety rules)
        actual_heating_action = info.get('heating_action_applied', action[0])
        metrics['action_counts']['heating'][actual_heating_action] += 1
        # NEW: Track delay actions (action > 1 means delay > 0)
        # Action 0 -> delay -1, Action 1 -> delay 0, Action 2+ -> delay 1+
        if action[1] > 1:  # Washer delay > 0
            metrics['action_counts']['washer_delay_actions'] += 1
        if action[2] > 1:  # Dishwasher delay > 0
            metrics['action_counts']['dishwasher_delay_actions'] += 1
        metrics['action_counts']['total_actions'] += 1
        
        top_temp = obs[1]
        bottom_temp = obs[2]
        avg_tank_temp = info.get('avg_tank_temp', top_temp)
        is_vacation = info.get('vacation_mode', False)
        hour_of_day = info.get('hour_of_day', 0)
        hours_until_return = info.get('hours_until_return', -1)
        
        # Track vacation metrics (using TOP LAYER temperature to match print statements)
        if is_vacation:
            # Count vacation occurrences (when vacation just started)
            if info.get('vacation_just_started', False):
                metrics['vacation_occurrences'] += 1
                metrics['last_vacation_preheating_temps'] = []  # Reset for new vacation
                # Record temperature at the very first hour of vacation
                metrics['tank_temps_at_vacation_start_hour'].append(float(top_temp))
            
            # Track heating level during preheating window (last 12 hours before return)
            if 0 < hours_until_return <= 12:
                # Record the temperature at the START of preheating (when hours_until_return == 12)
                if hours_until_return == 12:
                    metrics['tank_temps_preheating_start'].append(float(top_temp))
                
                metrics['tank_temps_7h_before_return'].append(float(top_temp))
                heating_applied = info.get('heating_action_applied', action[0])  # Use actual applied heating
                metrics['heating_levels_preheating'].append(float(heating_applied))
            
            # Track heating level during rest of vacation (not in preheating window)
            if hours_until_return > 6:
                heating_applied = info.get('heating_action_applied', action[0])  # Use actual applied heating
                metrics['heating_levels_rest_of_vacation'].append(float(heating_applied))
        
        # Track tank temperature at return (when vacation just ended)
        if info.get('vacation_just_ended', False):
            metrics['last_vacation_return_temp'] = float(top_temp)
            # Record the temperature at the END of preheating
            metrics['tank_temps_preheating_end'].append(metrics['last_vacation_return_temp'])
            # Add preheating temps to the list if we have any
            if metrics['last_vacation_preheating_temps']:
                metrics['tank_temps_7h_before_return'].extend(metrics['last_vacation_preheating_temps'])
            # Add return temp to the list
            if metrics['last_vacation_return_temp'] is not None:
                metrics['tank_temps_at_return'].append(metrics['last_vacation_return_temp'])
        
        # Collect raw histogram data (accumulate, don't normalize yet)
        metrics['top_temp_histogram'][hour_of_day] += float(top_temp)
        
        # Heating action contribution (normalized by level)
        heating_level = action[0]
        heating_contribution = heating_level / 4.0  # Normalize to 0-1
        metrics['heating_action_histogram'][hour_of_day] += heating_contribution
        
        if not is_vacation:
            if info.get('washer_load_transition', False):
                metrics['washer_loads'] += 1
                # Use the hour when the transition occurred, not the current hour
                transition_hour = info.get('washer_load_transition_hour', hour_of_day)
                metrics['washer_load_transition_histogram'][transition_hour] += 1.0
            if info.get('dishwasher_load_transition', False):
                metrics['dishwasher_loads'] += 1
                # Use the hour when the transition occurred, not the current hour
                transition_hour = info.get('dishwasher_load_transition_hour', hour_of_day)
                metrics['dishwasher_load_transition_histogram'][transition_hour] += 1.0
        
        day_of_year = info.get('day_of_year', 1)
        metrics['days_of_year'].append(int(day_of_year))
        
        if not is_vacation:
            metrics['top_temps_non_vacation'].append(float(top_temp))
            metrics['bottom_temps_non_vacation'].append(float(bottom_temp))
            metrics['avg_tank_temps_non_vacation'].append(float(avg_tank_temp))
            
            # Calculate actual energy cost from heating action APPLIED (after vacation control)
            # Each step is 1 hour (env.dt = 1.0)
            # Use heating_action_applied from info dict, which reflects actual heating after vacation override
            heating_action = info.get('heating_action_applied', action[0])
            power_levels = [0, 1000, 2000, 3000, 4000]
            power_watts = power_levels[heating_action]
            dt = 1.0  # 1 hour per step
            energy_kwh = power_watts / 1000.0 * dt
            electricity_price = info.get('electricity_price', 0.24)
            hourly_cost = energy_kwh * electricity_price
            
            metrics['hourly_costs_non_vacation'].append(float(hourly_cost))
            metrics['hourly_costs_all_days'].append(float(hourly_cost))
            
            if electricity_price <= 0.24:
                metrics['hourly_costs_offpeak_non_vacation'].append(float(hourly_cost))
            else:
                metrics['hourly_costs_peak_non_vacation'].append(float(hourly_cost))
            
            external_temp = info.get('ambient_temp', 15.0)
            metrics['external_air_temps_non_vacation'].append(float(external_temp))
        else:
            # Calculate actual energy cost from heating action APPLIED (after vacation control)
            # Each step is 1 hour (env.dt = 1.0)
            # Use heating_action_applied from info dict, which reflects actual heating after vacation override
            heating_action = info.get('heating_action_applied', action[0])
            power_levels = [0, 1000, 2000, 3000, 4000]
            power_watts = power_levels[heating_action]
            dt = 1.0  # 1 hour per step
            energy_kwh = power_watts / 1000.0 * dt
            electricity_price = info.get('electricity_price', 0.24)
            hourly_cost = energy_kwh * electricity_price
            
            metrics['hourly_costs_all_days'].append(float(hourly_cost))
            metrics['vacation_avg_temps'].append(float(avg_tank_temp))
        
        # ============================================================
        # NON-SMART PARALLEL TANK SIMULATION (Phase 2)
        # Step the non-smart tank with same environmental conditions
        # ============================================================
        vacation_duration = info.get('vacation_duration_days', 0)
        ambient_temp = info.get('ambient_temp', 15.0)
        inlet_temp = info.get('inlet_water_temp', 15.0)
        electricity_price = info.get('electricity_price', 0.24)
        
        # Calculate shower water usage for non-smart tank
        shower_events = info.get('shower_events', [])
        ns_shower_usage = sum(event.get('water_used', 40) for event in shower_events)
        
        # Get load transitions for non-smart appliances
        washer_load_transition = info.get('washer_load_transition', False)
        dishwasher_load_transition = info.get('dishwasher_load_transition', False)
        
        # Step the non-smart tank
        ns_result = ns_tank.step(
            is_vacation=is_vacation,
            vacation_duration=vacation_duration,
            ambient_temp=ambient_temp,
            inlet_temp=inlet_temp,
            shower_usage=ns_shower_usage,
            washer_load_transition=washer_load_transition,
            dishwasher_load_transition=dishwasher_load_transition,
            electricity_price=electricity_price,
            hour_of_day=hour_of_day
        )
        
        # Track non-smart heating distribution
        metrics['ns_heating_counts'][ns_result['heating_action']] += 1
        
        if not is_vacation:
            # Track non-smart temperatures
            metrics['ns_top_temps_non_vacation'].append(ns_result['top_temp'])
            metrics['ns_bottom_temps_non_vacation'].append(ns_result['bottom_temp'])
            metrics['ns_avg_tank_temps_non_vacation'].append(ns_result['avg_temp'])
            
            # Track non-smart costs
            metrics['ns_hourly_costs_non_vacation'].append(ns_result['hourly_cost'])
            metrics['ns_hourly_costs_all_days'].append(ns_result['hourly_cost'])
            
            if ns_result['is_offpeak']:
                metrics['ns_hourly_costs_offpeak_non_vacation'].append(ns_result['hourly_cost'])
            else:
                metrics['ns_hourly_costs_peak_non_vacation'].append(ns_result['hourly_cost'])
            
            # Track non-smart shower comfort (using non-smart tank temperature)
            for event in shower_events:
                ns_total_showers += 1
                desired_temp = event.get('desired_temp', 40)
                # Non-smart shower uses non-smart tank's shower temperature (before shower water usage)
                ns_actual_temp = ns_result['shower_water_temp']
                if ns_actual_temp < desired_temp:
                    metrics['ns_cold_showers'] += 1
                    temp_diff = desired_temp - ns_actual_temp
                    metrics['ns_shower_cold_temp_differences'].append(temp_diff)
            
            # Track non-smart washer performance
            if ns_result['washer_started']:
                ns_washer_starts += 1
                ns_washer_temp = ns_result['washer_water_temp']
                metrics['ns_washer_cold_water_temps'].append(ns_washer_temp)
                
                if ns_washer_temp < 54.0:
                    metrics['ns_washer_cold_starts'] += 1
                    temp_diff = 54.0 - ns_washer_temp
                    metrics['ns_washer_cold_temp_differences'].append(temp_diff)  # NEW: Track cold temp diff
                    metrics['ns_washer_temp_differences'].append(temp_diff)
                
                # Non-smart timing (immediate start = same as load time)
                if 22 <= hour_of_day or hour_of_day < 4:
                    metrics['ns_washer_starts_optimal'] += 1
                else:
                    metrics['ns_washer_starts_suboptimal'] += 1
                
                if 4 <= hour_of_day < 10:
                    metrics['ns_washer_peak_starts'] += 1
                else:
                    metrics['ns_washer_offpeak_starts'] += 1
            
            # Track non-smart dishwasher performance
            if ns_result['dishwasher_started']:
                ns_dishwasher_starts += 1
                ns_dishwasher_temp = ns_result['dishwasher_water_temp']
                metrics['ns_dishwasher_cold_water_temps'].append(ns_dishwasher_temp)
                
                if ns_dishwasher_temp < 49.0:
                    metrics['ns_dishwasher_cold_starts'] += 1
                    temp_diff = 49.0 - ns_dishwasher_temp
                    metrics['ns_dishwasher_cold_temp_differences'].append(temp_diff)  # NEW: Track cold temp diff
                    metrics['ns_dishwasher_temp_differences'].append(temp_diff)
                
                # Non-smart timing (immediate start = same as load time)
                if 0 <= hour_of_day < 4:
                    metrics['ns_dishwasher_starts_optimal'] += 1
                else:
                    metrics['ns_dishwasher_starts_suboptimal'] += 1
                
                if 4 <= hour_of_day < 10:
                    metrics['ns_dishwasher_peak_starts'] += 1
                else:
                    metrics['ns_dishwasher_offpeak_starts'] += 1
        else:
            # Vacation: track non-smart vacation temps and costs
            metrics['ns_vacation_avg_temps'].append(ns_result['avg_temp'])
            metrics['ns_hourly_costs_all_days'].append(ns_result['hourly_cost'])
        
        if not is_vacation:
            shower_events = info.get('shower_events', [])
            for event in shower_events:
                metrics['total_showers'] += 1
                actual_temp = event.get('actual_temp', 0)
                desired_temp = event.get('desired_temp', 40)
                person_id = event.get('person_id', 0)
                
                # DEBUG: Count showers by person
                if not hasattr(metrics, '_shower_debug'):
                    metrics['_shower_debug'] = [0, 0, 0, 0]
                if person_id < 4:
                    metrics['_shower_debug'][person_id] += 1
                
                # Add to person-specific histogram
                if person_id < 4:
                    metrics[f'shower_person{person_id}_histogram'][hour_of_day] += 1.0
                
                if actual_temp < desired_temp:
                    metrics['cold_showers'] += 1
                    temp_diff = desired_temp - actual_temp
                    metrics['shower_cold_temp_differences'].append(temp_diff)
        
        if not is_vacation and info.get('washer_started', False):
            metrics['washer_starts'] += 1
            metrics['washer_start_histogram'][hour_of_day] += 1.0
            washer_water_temp = info.get('washer_water_temp', top_temp)
            if washer_water_temp < 54.0:
                metrics['washer_cold_starts'] += 1
                temp_diff = 54.0 - washer_water_temp
                metrics['washer_cold_temp_differences'].append(temp_diff)  # NEW: Track cold temp diff
            else:
                metrics['washer_cold_temp_differences'].append(0.0)  # NEW: Track 0 if not cold
            
            washer_delay = info.get('washer_delay_hours', 0)
            if washer_delay > 0:
                metrics['washer_delays'].append(washer_delay)
            
            if 22 <= hour_of_day or hour_of_day < 4:
                metrics['washer_starts_optimal'] += 1
            else:
                metrics['washer_starts_suboptimal'] += 1
            
            if 4 <= hour_of_day < 10:
                metrics['washer_peak_starts'] += 1
            else:
                metrics['washer_offpeak_starts'] += 1
            
            metrics['washer_cold_water_temps'].append(washer_water_temp)
            if washer_water_temp < 54.0:
                temp_diff = 54.0 - washer_water_temp
                metrics['washer_temp_differences'].append(temp_diff)
        
        if not is_vacation and info.get('washer_missed_cycle', False):
            metrics['washer_missed_cycles'] += 1
        
        if not is_vacation and info.get('dishwasher_started', False):
            metrics['dishwasher_starts'] += 1
            metrics['dishwasher_start_histogram'][hour_of_day] += 1.0
            dishwasher_water_temp = info.get('dishwasher_water_temp', top_temp)
            metrics['dishwasher_cold_water_temps'].append(dishwasher_water_temp)
            
            if dishwasher_water_temp < 49.0:
                metrics['dishwasher_cold_starts'] += 1
                temp_diff = 49.0 - dishwasher_water_temp
                metrics['dishwasher_cold_temp_differences'].append(temp_diff)  # NEW: Track cold temp diff
            else:
                metrics['dishwasher_cold_temp_differences'].append(0.0)  # NEW: Track 0 if not cold
            
            dishwasher_delay = info.get('dishwasher_delay_hours', 0)
            if dishwasher_delay > 0:
                metrics['dishwasher_delays'].append(dishwasher_delay)
            
            if 0 <= hour_of_day < 4:
                metrics['dishwasher_starts_optimal'] += 1
            else:
                metrics['dishwasher_starts_suboptimal'] += 1
            
            if 4 <= hour_of_day < 10:
                metrics['dishwasher_peak_starts'] += 1
            else:
                metrics['dishwasher_offpeak_starts'] += 1
    
    # Calculate days correctly
    # non_vacation_days = hours of non-vacation / 24
    # vacation_days = hours of vacation / 24
    # total_days = non_vacation_days + vacation_days
    metrics['non_vacation_days'] = len(metrics['top_temps_non_vacation']) / 24.0 if metrics['top_temps_non_vacation'] else 0
    metrics['vacation_days'] = len(metrics['vacation_avg_temps']) / 24.0 if metrics['vacation_avg_temps'] else 0
    metrics['total_days'] = metrics['non_vacation_days'] + metrics['vacation_days']
    
    # Weights: energy (10.0), comfort (2.0), efficiency (1.0), appliances (0.5), scheduling (0.5), mixing_efficiency (1.0), vacation (2.0)
    reward_energy_weighted = np.mean(metrics['reward_components']['energy']) * 10.0 if metrics['reward_components']['energy'] else 0
    reward_comfort_weighted = np.mean(metrics['reward_components']['comfort']) * 2.0 if metrics['reward_components']['comfort'] else 0
    reward_efficiency_weighted = np.mean(metrics['reward_components']['efficiency']) * 1.0 if metrics['reward_components']['efficiency'] else 0
    reward_appliances_weighted = np.mean(metrics['reward_components']['appliances']) * 0.5 if metrics['reward_components']['appliances'] else 0
    reward_scheduling_weighted = np.mean(metrics['reward_components']['scheduling']) * 0.5 if metrics['reward_components']['scheduling'] else 0
    reward_mixing_efficiency_weighted = np.mean(metrics['reward_components']['mixing_efficiency']) * 1.0 if metrics['reward_components']['mixing_efficiency'] else 0
    reward_stability_weighted = np.mean(metrics['reward_components']['vacation']) * 2.0 if metrics['reward_components']['vacation'] else 0
    
    derived_metrics = {
        'avg_reward_per_episode': metrics['total_reward'] / num_episodes,
        'avg_reward_per_step': metrics['total_reward'] / metrics['total_steps'] if metrics['total_steps'] > 0 else 0,
        'reward_energy_weighted': reward_energy_weighted,
        'reward_comfort_weighted': reward_comfort_weighted,
        'reward_efficiency_weighted': reward_efficiency_weighted,
        'reward_appliances_weighted': reward_appliances_weighted,
        'reward_scheduling_weighted': reward_scheduling_weighted,
        'reward_mixing_efficiency_weighted': reward_mixing_efficiency_weighted,
        'reward_stability_weighted': reward_stability_weighted,
        'avg_top_temperature': np.mean(metrics['top_temps_non_vacation']) if metrics['top_temps_non_vacation'] else 0,
        'avg_bottom_temperature': np.mean(metrics['bottom_temps_non_vacation']) if metrics['bottom_temps_non_vacation'] else 0,
        'avg_tank_temperature_non_vacation': np.mean(metrics['avg_tank_temps_non_vacation']) if metrics['avg_tank_temps_non_vacation'] else 0,
        'min_tank_temperature_vacation': min(metrics['vacation_avg_temps']) if metrics['vacation_avg_temps'] else 0,
        'avg_electrical_cost_per_day': (sum(metrics['hourly_costs_non_vacation']) / metrics['non_vacation_days']) if metrics['non_vacation_days'] > 0 else 0,
        'avg_total_daily_cost_all_days': (sum(metrics['hourly_costs_all_days']) / (len(metrics['hourly_costs_all_days']) / 24.0)) if len(metrics['hourly_costs_all_days']) > 0 else 0,
        'offpeak_cost_percentage': (sum(metrics['hourly_costs_offpeak_non_vacation']) / sum(metrics['hourly_costs_non_vacation']) * 100) if sum(metrics['hourly_costs_non_vacation']) > 0 else 0,
        'peak_cost_percentage': (sum(metrics['hourly_costs_peak_non_vacation']) / sum(metrics['hourly_costs_non_vacation']) * 100) if sum(metrics['hourly_costs_non_vacation']) > 0 else 0,
        'avg_external_air_temperature': np.mean(metrics['external_air_temps_non_vacation']) if metrics['external_air_temps_non_vacation'] else 0,
        'min_external_air_temperature': min(metrics['external_air_temps_non_vacation']) if metrics['external_air_temps_non_vacation'] else 0,
        'max_external_air_temperature': max(metrics['external_air_temps_non_vacation']) if metrics['external_air_temps_non_vacation'] else 0,
        'avg_daily_showers': (metrics['total_showers'] / metrics['total_days']) if metrics['total_days'] > 0 else 0,
        'avg_daily_washer_loads': (metrics['washer_loads'] / metrics['total_days']) if metrics['total_days'] > 0 else 0,
        'avg_daily_washer_starts': (metrics['washer_starts'] / metrics['total_days']) if metrics['total_days'] > 0 else 0,
        'avg_daily_dishwasher_loads': (metrics['dishwasher_loads'] / metrics['total_days']) if metrics['total_days'] > 0 else 0,
        'avg_daily_dishwasher_starts': (metrics['dishwasher_starts'] / metrics['total_days']) if metrics['total_days'] > 0 else 0,
        'cold_shower_percentage': (metrics['cold_showers'] / metrics['total_showers'] * 100) if metrics['total_showers'] > 0 else 0,
        'avg_shower_cold_temp_difference': np.mean(metrics['shower_cold_temp_differences']) if metrics['shower_cold_temp_differences'] else 0,
        'worst_shower_cold_temp_difference': max(metrics['shower_cold_temp_differences']) if metrics['shower_cold_temp_differences'] else 0,  # NEW
        'washer_cold_start_percentage': (metrics['washer_cold_starts'] / metrics['washer_starts'] * 100) if metrics['washer_starts'] > 0 else 0,
        'avg_washer_cold_temp_difference': np.mean(metrics['washer_cold_temp_differences']) if metrics['washer_cold_temp_differences'] else 0,  # NEW
        'worst_washer_cold_temp_difference': max(metrics['washer_cold_temp_differences']) if metrics['washer_cold_temp_differences'] else 0,  # NEW
        'dishwasher_cold_start_percentage': (metrics['dishwasher_cold_starts'] / metrics['dishwasher_starts'] * 100) if metrics['dishwasher_starts'] > 0 else 0,
        'avg_dishwasher_cold_temp_difference': np.mean(metrics['dishwasher_cold_temp_differences']) if metrics['dishwasher_cold_temp_differences'] else 0,  # NEW
        'worst_dishwasher_cold_temp_difference': max(metrics['dishwasher_cold_temp_differences']) if metrics['dishwasher_cold_temp_differences'] else 0,  # NEW
        'washer_missed_percentage': ((1 - metrics['washer_starts'] / metrics['washer_loads']) * 100) if metrics['washer_loads'] > 0 else 0,
        'dishwasher_missed_percentage': ((1 - metrics['dishwasher_starts'] / metrics['dishwasher_loads']) * 100) if metrics['dishwasher_loads'] > 0 else 0,
        'washer_missed_cycles': metrics['washer_missed_cycles'],
        'dishwasher_missed_cycles': metrics['dishwasher_missed_cycles'],
        'total_showers': metrics['total_showers'],
        'total_cold_showers': metrics['cold_showers'],
        'total_washer_starts': metrics['washer_starts'],
        'total_dishwasher_starts': metrics['dishwasher_starts'],
        'heating_distribution': [count / metrics['action_counts']['total_actions'] * 100 for count in metrics['action_counts']['heating']],
        'washer_delay_action_percentage': metrics['action_counts']['washer_delay_actions'] / metrics['action_counts']['total_actions'] * 100 if metrics['action_counts']['total_actions'] > 0 else 0,
        'dishwasher_delay_action_percentage': metrics['action_counts']['dishwasher_delay_actions'] / metrics['action_counts']['total_actions'] * 100 if metrics['action_counts']['total_actions'] > 0 else 0,
        'avg_washer_delay_hours': np.mean(metrics['washer_delays']) if metrics['washer_delays'] else 0,
        'avg_dishwasher_delay_hours': np.mean(metrics['dishwasher_delays']) if metrics['dishwasher_delays'] else 0,
        'simultaneous_start_percentage': (eval_env.total_simultaneous_start_days / eval_env.total_both_loaded_days * 100) if eval_env.total_both_loaded_days > 0 else 0,
        'dishwasher_before_washer_percentage': (eval_env.total_dishwasher_before_washer_days / eval_env.total_both_loaded_days * 100) if eval_env.total_both_loaded_days > 0 else 0,
        'washer_optimal_timing_percentage': (metrics['washer_starts_optimal'] / metrics['washer_starts'] * 100) if metrics['washer_starts'] > 0 else 0,
        'dishwasher_optimal_timing_percentage': (metrics['dishwasher_starts_optimal'] / metrics['dishwasher_starts'] * 100) if metrics['dishwasher_starts'] > 0 else 0,
        'washer_peak_percentage': (metrics['washer_peak_starts'] / (metrics['washer_peak_starts'] + metrics['washer_offpeak_starts']) * 100) if (metrics['washer_peak_starts'] + metrics['washer_offpeak_starts']) > 0 else 0,
        'dishwasher_peak_percentage': (metrics['dishwasher_peak_starts'] / (metrics['dishwasher_peak_starts'] + metrics['dishwasher_offpeak_starts']) * 100) if (metrics['dishwasher_peak_starts'] + metrics['dishwasher_offpeak_starts']) > 0 else 0,
        'avg_washer_water_temp': np.mean(metrics['washer_cold_water_temps']) if metrics['washer_cold_water_temps'] else 0,
        'avg_washer_cold_temp_difference': np.mean(metrics['washer_cold_temp_differences']) if metrics['washer_cold_temp_differences'] else 0,
        'avg_dishwasher_water_temp': np.mean(metrics['dishwasher_cold_water_temps']) if metrics['dishwasher_cold_water_temps'] else 0,
        'avg_dishwasher_cold_temp_difference': np.mean(metrics['dishwasher_cold_temp_differences']) if metrics['dishwasher_cold_temp_differences'] else 0,
        'avg_day_of_year': np.mean(metrics['days_of_year']) if metrics['days_of_year'] else 1,
        'min_day_of_year': min(metrics['days_of_year']) if metrics['days_of_year'] else 1,
        'max_day_of_year': max(metrics['days_of_year']) if metrics['days_of_year'] else 1,
        'vacation_occurrences': metrics['vacation_occurrences'],
        'avg_tank_temp_7h_before_return': np.mean(metrics['tank_temps_7h_before_return']) if metrics['tank_temps_7h_before_return'] else 0,
        'avg_tank_temp_at_return': np.mean(metrics['tank_temps_at_return']) if metrics['tank_temps_at_return'] else 0,
        # Non-smart baseline metrics (Phase 2: Full parallel tank simulation)
        'ns_avg_electrical_cost_per_day': (sum(metrics['ns_hourly_costs_non_vacation']) / metrics['non_vacation_days']) if metrics['non_vacation_days'] > 0 else 0,
        'ns_avg_total_daily_cost_all_days': (sum(metrics['ns_hourly_costs_all_days']) / (len(metrics['ns_hourly_costs_all_days']) / 24.0)) if len(metrics['ns_hourly_costs_all_days']) > 0 else 0,
        'ns_offpeak_cost_percentage': (sum(metrics['ns_hourly_costs_offpeak_non_vacation']) / sum(metrics['ns_hourly_costs_non_vacation']) * 100) if sum(metrics['ns_hourly_costs_non_vacation']) > 0 else 0,
        'ns_peak_cost_percentage': (sum(metrics['ns_hourly_costs_peak_non_vacation']) / sum(metrics['ns_hourly_costs_non_vacation']) * 100) if sum(metrics['ns_hourly_costs_non_vacation']) > 0 else 0,
        'ns_heating_distribution': [count / sum(metrics['ns_heating_counts']) * 100 if sum(metrics['ns_heating_counts']) > 0 else 0 for count in metrics['ns_heating_counts']],
        # Non-smart temperature metrics
        'ns_avg_top_temperature': np.mean(metrics['ns_top_temps_non_vacation']) if metrics['ns_top_temps_non_vacation'] else 0,
        'ns_avg_bottom_temperature': np.mean(metrics['ns_bottom_temps_non_vacation']) if metrics['ns_bottom_temps_non_vacation'] else 0,
        'ns_avg_tank_temperature_non_vacation': np.mean(metrics['ns_avg_tank_temps_non_vacation']) if metrics['ns_avg_tank_temps_non_vacation'] else 0,
        'ns_min_tank_temperature_vacation': min(metrics['ns_vacation_avg_temps']) if metrics['ns_vacation_avg_temps'] else 0,
        # Non-smart comfort metrics
        'ns_cold_shower_percentage': (metrics['ns_cold_showers'] / ns_total_showers * 100) if ns_total_showers > 0 else 0,
        'ns_avg_shower_cold_temp_difference': np.mean(metrics['ns_shower_cold_temp_differences']) if metrics['ns_shower_cold_temp_differences'] else 0,
        'ns_worst_shower_cold_temp_difference': max(metrics['ns_shower_cold_temp_differences']) if metrics['ns_shower_cold_temp_differences'] else 0,  # NEW
        'ns_total_showers': ns_total_showers,
        'ns_total_cold_showers': metrics['ns_cold_showers'],
        # Non-smart washer metrics
        'ns_washer_cold_start_percentage': (metrics['ns_washer_cold_starts'] / ns_washer_starts * 100) if ns_washer_starts > 0 else 0,
        'ns_avg_washer_water_temp': np.mean(metrics['ns_washer_cold_water_temps']) if metrics['ns_washer_cold_water_temps'] else 0,
        'ns_avg_washer_cold_temp_difference': np.mean(metrics['ns_washer_cold_temp_differences']) if metrics['ns_washer_cold_temp_differences'] else 0,  # NEW
        'ns_worst_washer_cold_temp_difference': max(metrics['ns_washer_cold_temp_differences']) if metrics['ns_washer_cold_temp_differences'] else 0,  # NEW
        'ns_washer_optimal_timing_percentage': (metrics['ns_washer_starts_optimal'] / ns_washer_starts * 100) if ns_washer_starts > 0 else 0,
        'ns_washer_peak_percentage': (metrics['ns_washer_peak_starts'] / (metrics['ns_washer_peak_starts'] + metrics['ns_washer_offpeak_starts']) * 100) if (metrics['ns_washer_peak_starts'] + metrics['ns_washer_offpeak_starts']) > 0 else 0,
        'ns_total_washer_starts': ns_washer_starts,
        # Non-smart dishwasher metrics
        'ns_dishwasher_cold_start_percentage': (metrics['ns_dishwasher_cold_starts'] / ns_dishwasher_starts * 100) if ns_dishwasher_starts > 0 else 0,
        'ns_avg_dishwasher_water_temp': np.mean(metrics['ns_dishwasher_cold_water_temps']) if metrics['ns_dishwasher_cold_water_temps'] else 0,
        'ns_avg_dishwasher_cold_temp_difference': np.mean(metrics['ns_dishwasher_cold_temp_differences']) if metrics['ns_dishwasher_cold_temp_differences'] else 0,  # NEW
        'ns_worst_dishwasher_cold_temp_difference': max(metrics['ns_dishwasher_cold_temp_differences']) if metrics['ns_dishwasher_cold_temp_differences'] else 0,  # NEW
        'ns_dishwasher_optimal_timing_percentage': (metrics['ns_dishwasher_starts_optimal'] / ns_dishwasher_starts * 100) if ns_dishwasher_starts > 0 else 0,
        'ns_dishwasher_peak_percentage': (metrics['ns_dishwasher_peak_starts'] / (metrics['ns_dishwasher_peak_starts'] + metrics['ns_dishwasher_offpeak_starts']) * 100) if (metrics['ns_dishwasher_peak_starts'] + metrics['ns_dishwasher_offpeak_starts']) > 0 else 0,
        'ns_total_dishwasher_starts': ns_dishwasher_starts,
    }
    
    metrics.update(derived_metrics)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train smart home model with delay-based control')
    parser.add_argument('pretrained_model_path', type=str, help='Path to pretrained model (use "None" for scratch)')
    parser.add_argument('learning_rate', type=float, help='Learning rate for PPO (e.g., 0.0003)')
    parser.add_argument('thr_normal', type=float, help='Non-smart normal operation threshold (deg C)')
    parser.add_argument('thr_vacation', type=float, help='Non-smart vacation mode threshold (deg C)')
    parser.add_argument('num_iterations', type=int, help='Number of iterations to train')
    parser.add_argument('short_report', type=int, help='Short report interval (iterations)')
    parser.add_argument('long_report', type=int, help='Long report interval (iterations)')
    args = parser.parse_args()
    
    pretrained_model_path = args.pretrained_model_path
    learning_rate = args.learning_rate
    thr_normal = args.thr_normal
    thr_vacation = args.thr_vacation
    num_iterations = args.num_iterations
    short_report = args.short_report
    long_report = args.long_report
    
    # Handle string "None" from command line
    if pretrained_model_path == "None":
        pretrained_model_path = None
    
    print("="*120)
    print(f"TRAINING WITH {num_iterations} ITERATIONS (DELAY-BASED CONTROL)")
    if pretrained_model_path:
        print(f"Pretrained Model: {pretrained_model_path}")
    else:
        print("Starting from scratch (no pretrained model)")
    print(f"Learning Rate: {learning_rate}")
    print(f"Non-Smart Thresholds: Normal={thr_normal}C, Vacation={thr_vacation}C")
    print(f"Short Report every {short_report} iterations, Long Report every {long_report} iterations")
    print("="*120)
    print()
    
    if pretrained_model_path and not os.path.exists(pretrained_model_path):
        print(f"ERROR: Pretrained model not found at {pretrained_model_path}")
        sys.exit(1)
    
    print("Creating training environment...")
    base_env = SmartHomeWaterHeaterEnv()
    
    if pretrained_model_path:
        print("Loading pretrained PPO model...")
        model = PPO.load(pretrained_model_path, env=base_env, device='cpu')
    else:
        print("Creating new PPO model with enhanced architecture...")
        policy_kwargs = dict(
            net_arch=[dict(pi=[512, 256, 128, 64, 32], vf=[512, 256, 128, 64, 32])]
        )
        model = PPO(
            MlpPolicy,
            base_env,
            policy_kwargs=policy_kwargs,
            learning_rate=learning_rate,  # Use provided learning rate
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            verbose=1,
            device='cpu'
        )
    
    callback = ProgressReportCallback(
        num_iterations=num_iterations,
        short_report_interval=short_report,
        long_report_interval=long_report,
        steps_per_iteration=168,
        evaluate_func=lambda model, env, num_episodes: evaluate_model_comprehensive(model, env, num_episodes, thr_normal, thr_vacation),
        checkpoint_interval=1000,
        thr_normal=thr_normal,
        thr_vacation=thr_vacation,
        base_lr=learning_rate,
        verbose=1
    )
    
    print(f"Starting training for {num_iterations} iterations...")
    print(f"Short report every {short_report} iter, Long report every {long_report} iter")
    print(f"Total days = {num_iterations * 70}")
    print()
    model.learn(total_timesteps=num_iterations*168, callback=callback)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if pretrained_model_path:
        final_model_path = f"models/delay_control_{num_iterations}iter_pretrained_final_{timestamp}.zip"
    else:
        final_model_path = f"models/delay_control_{num_iterations}iter_final_{timestamp}.zip"
    print(f"\nSaving final model: {final_model_path}")
    model.save(final_model_path)
    
    print("\n" + "="*120)
    print("[SUCCESS] TRAINING COMPLETED SUCCESSFULLY")
    print("="*120)
