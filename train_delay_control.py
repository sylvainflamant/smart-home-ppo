"""
Parameterized Training Script with Delay-Based Control
Usage: python train_delay_control.py <pretrained_model_path> <learning_rate> <thr_normal> <thr_vacation> <num_iterations> <short_report> <long_report> [--n_repeats N]
Example: python train_delay_control.py models/pretrained_model_V2.4.zip 0.00003 54 25 3000 10 50 --n_repeats 1

NEW DELAY-BASED ACTION SPACE:
- Action space: MultiDiscrete([5, 8, 8])
- Heating: 0-4 (off, 1250W, 2500W, 3750W, 5000W)
- Washer delay: 0-7 (maps to 0-7 hours, penalty for >= 6h)
- Dishwasher delay: 0-7 (maps to 0-7 hours, penalty for >= 6h)

All metrics captured during training (no separate evaluation).
"""

import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import sys
import argparse
sys.path.insert(0, 'src')

# Force CPU-only mode for stable training
import torch
torch.cuda.is_available = lambda: False

import random
import numpy as np
from datetime import datetime
from environment.smart_home_water_env import SmartHomeWaterHeaterEnv
from stable_baselines3 import PPO
from stable_baselines3.ppo import MlpPolicy
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from datetime import datetime
import json
import numpy as np
import csv


def get_nonsmart_heating_action(tank_temp, is_vacation, vacation_duration, thr_normal=50.0, thr_vacation=20.0):
    """
    Determine heating action for non-smart baseline system.
    Uses simple threshold-based control without any optimization.
    
    Assumes user forgets to set vacation mode 50% of the time for vacations < 5 days.
    """
    if is_vacation:
        if vacation_duration < 5:
            if np.random.random() < 0.5:
                threshold = thr_normal
            else:
                threshold = thr_vacation
        else:
            threshold = thr_vacation
    else:
        threshold = thr_normal
    
    temp_deficit = threshold - tank_temp
    
    if temp_deficit >= 28:
        return 4
    elif temp_deficit >= 15:
        return 3
    elif temp_deficit >= 7:
        return 2
    elif temp_deficit >= 0:
        return 1
    else:
        return 0


class NonSmartTank:
    """
    Parallel tank simulation for non-smart baseline comparison.
    Uses same physics as smart system but with threshold-based heating control.
    Appliances start immediately (no delays).
    """
    
    def __init__(self, initial_temp=45.0, thr_normal=50.0, thr_vacation=20.0):
        self.tank_layers = 10
        self.tank_capacity = 200
        self.layer_volume = self.tank_capacity / self.tank_layers
        self.water_density = 1000
        self.c_water = 4186
        self.heating_efficiency = 0.95
        self.dt = 0.1
        self.substeps = 10
        self.min_safe_temp = 2.0
        self.max_temp = 90.0
        self.thermal_conductivity = 0.6
        
        self.thr_normal = thr_normal
        self.thr_vacation = thr_vacation
        
        self.layer_temps = np.full(self.tank_layers, initial_temp, dtype=np.float64)
        
        self.washer_loaded = False
        self.dishwasher_loaded = False
        
    def reset(self, initial_temp=45.0):
        self.layer_temps = np.full(self.tank_layers, initial_temp, dtype=np.float64)
        self.washer_loaded = False
        self.dishwasher_loaded = False
        
    def get_top_temp(self):
        return float(np.mean(self.layer_temps[-2:]))
    
    def get_bottom_temp(self):
        return float(np.mean(self.layer_temps[:2]))
    
    def get_avg_temp(self):
        return float(np.mean(self.layer_temps))
    
    def simulate_thermal_dynamics(self, heating_action, ambient_temp):
        for substep in range(self.substeps):
            if heating_action > 0 and np.max(self.layer_temps) > 95.0:
                heating_action = 0
            
            if heating_action > 0:
                power_levels = [0, 1000, 2000, 3000, 4000]
                heating_power = power_levels[heating_action] * self.heating_efficiency
                energy_added = heating_power * self.dt * 3600
                distribution = [0.248818, 0.191398, 0.147230, 0.113254, 0.087118, 
                               0.067014, 0.051549, 0.039653, 0.030502, 0.023463]
                layer_mass = self.layer_volume * self.water_density / 1000
                
                for i in range(min(self.tank_layers, len(distribution))):
                    temp_increase = (energy_added * distribution[i]) / (layer_mass * self.c_water)
                    self.layer_temps[i] += temp_increase
            
            buoyancy_mixing_rate = 2.0
            convection_rate = 1.5
            
            for i in range(self.tank_layers - 1):
                if self.layer_temps[i] > self.layer_temps[i + 1]:
                    temp_diff = self.layer_temps[i] - self.layer_temps[i + 1]
                    mixing_fraction = buoyancy_mixing_rate * self.dt * min(1.0, temp_diff / 2.5)
                    avg_temp = (self.layer_temps[i] + self.layer_temps[i + 1]) / 2.0
                    self.layer_temps[i] = self.layer_temps[i] * (1 - mixing_fraction) + avg_temp * mixing_fraction
                    self.layer_temps[i + 1] = self.layer_temps[i + 1] * (1 - mixing_fraction) + avg_temp * mixing_fraction
            
            for i in range(self.tank_layers - 1):
                if self.layer_temps[i] > self.layer_temps[i + 1]:
                    temp_diff = self.layer_temps[i] - self.layer_temps[i + 1]
                    heat_transfer_fraction = convection_rate * self.dt * min(1.0, temp_diff / 2.5)
                    temp_to_transfer = self.layer_temps[i] * heat_transfer_fraction
                    self.layer_temps[i] -= temp_to_transfer * 0.96
                    self.layer_temps[i + 1] += temp_to_transfer * 0.96
            
            for i in range(self.tank_layers - 1):
                temp_diff = self.layer_temps[i + 1] - self.layer_temps[i]
                conduction_rate = 2.0
                heat_transfer_fraction = conduction_rate * self.dt
                temp_change = heat_transfer_fraction * temp_diff
                self.layer_temps[i] += temp_change
                self.layer_temps[i + 1] -= temp_change
            
            heat_loss_coefficient = 0.75
            total_surface_area = 3.85
            surface_area_per_layer = total_surface_area / self.tank_layers
            
            for i in range(self.tank_layers):
                temp_diff = self.layer_temps[i] - ambient_temp
                heat_loss_watts = heat_loss_coefficient * surface_area_per_layer * temp_diff
                heat_loss_joules = heat_loss_watts * self.dt * 3600
                layer_mass = self.layer_volume * self.water_density / 1000
                temp_drop = heat_loss_joules / (layer_mass * self.c_water)
                self.layer_temps[i] -= temp_drop
    
    def simulate_water_usage(self, usage_liters, inlet_temp):
        if usage_liters <= 0:
            return
        
        layers_affected = min(usage_liters / self.layer_volume, self.tank_layers)
        complete_layers = int(layers_affected)
        partial_layer = layers_affected - complete_layers
        
        for _ in range(complete_layers):
            for j in range(self.tank_layers - 1, 0, -1):
                self.layer_temps[j] = self.layer_temps[j - 1]
            self.layer_temps[0] = inlet_temp
        
        if partial_layer > 0:
            old_temps = self.layer_temps.copy()
            for i in range(self.tank_layers):
                if i == 0:
                    self.layer_temps[0] = (
                        old_temps[0] * (1 - partial_layer) +
                        inlet_temp * partial_layer
                    )
                else:
                    self.layer_temps[i] = (
                        old_temps[i] * (1 - partial_layer) +
                        old_temps[i - 1] * partial_layer
                    )
    
    def step(self, is_vacation, vacation_duration, ambient_temp, inlet_temp,
             shower_usage, washer_load_transition, dishwasher_load_transition,
             electricity_price, hour_of_day):
        avg_temp = self.get_avg_temp()
        heating_action = get_nonsmart_heating_action(avg_temp, is_vacation, vacation_duration, 
                                                      self.thr_normal, self.thr_vacation)
        
        self.simulate_thermal_dynamics(heating_action, ambient_temp)
        
        shower_water_temp = self.get_top_temp()
        
        if shower_usage > 0:
            self.simulate_water_usage(shower_usage, inlet_temp)
        
        washer_started = False
        dishwasher_started = False
        washer_water_temp = 0.0
        dishwasher_water_temp = 0.0
        
        if not is_vacation:
            if washer_load_transition:
                self.washer_loaded = True
            
            if self.washer_loaded:
                washer_started = True
                washer_water_temp = self.get_top_temp()
                # Use same water amount as smart system (70L total) with mixing
                total_washer_water = 70
                desired_washer_temp = 54.0  # Same optimal temp as smart system
                if washer_water_temp > desired_washer_temp:
                    temp_diff = washer_water_temp - inlet_temp
                    if temp_diff > 0.1:
                        hot_ratio = (desired_washer_temp - inlet_temp) / temp_diff
                        hot_ratio = max(0.0, min(1.0, hot_ratio))
                    else:
                        hot_ratio = 1.0
                    actual_hot = total_washer_water * hot_ratio
                else:
                    actual_hot = float(total_washer_water)
                self.simulate_water_usage(actual_hot, inlet_temp)
                self.washer_loaded = False
            
            if dishwasher_load_transition:
                self.dishwasher_loaded = True
            
            if self.dishwasher_loaded:
                dishwasher_started = True
                dishwasher_water_temp = self.get_top_temp()
                # Use same water amount as smart system (16L total) with mixing
                total_dw_water = 16
                desired_dw_temp = 49.0  # Same optimal temp as smart system
                if dishwasher_water_temp > desired_dw_temp:
                    temp_diff = dishwasher_water_temp - inlet_temp
                    if temp_diff > 0.1:
                        hot_ratio = (desired_dw_temp - inlet_temp) / temp_diff
                        hot_ratio = max(0.0, min(1.0, hot_ratio))
                    else:
                        hot_ratio = 1.0
                    actual_hot = total_dw_water * hot_ratio
                else:
                    actual_hot = float(total_dw_water)
                self.simulate_water_usage(actual_hot, inlet_temp)
                self.dishwasher_loaded = False
        
        power_levels = [0, 1000, 2000, 3000, 4000]
        power_watts = power_levels[heating_action]
        energy_kwh = power_watts / 1000.0 * 1.0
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
    """
    if iteration < 100:
        return base_lr / 10.0
    elif iteration < 200:
        progress = (iteration - 100) / 100.0
        lr_start = base_lr / 10.0
        lr_end = base_lr * 2.0
        return lr_start + (lr_end - lr_start) * progress
    elif iteration < 300:
        progress = (iteration - 200) / 100.0
        lr_start = base_lr * 2.0
        lr_end = base_lr
        return lr_start + (lr_end - lr_start) * progress
    else:
        return base_lr


class ProgressReportCallback(BaseCallback):
    """Custom callback to report comprehensive metrics every N iterations.
    All metrics captured during training steps (no separate evaluation)."""
    
    def __init__(self, num_iterations, short_report_interval=10, long_report_interval=50,
                 steps_per_iteration=192, checkpoint_interval=1000,
                 thr_normal=50.0, thr_vacation=20.0, base_lr=0.0003,
                 n_repeats=0, verbose=0):
        super().__init__(verbose)
        self.num_iterations = num_iterations
        self.short_report_interval = short_report_interval
        self.long_report_interval = long_report_interval
        self.steps_per_iteration = steps_per_iteration
        self.checkpoint_interval = checkpoint_interval
        self.thr_normal = thr_normal
        self.thr_vacation = thr_vacation
        self.base_lr = base_lr
        self.n_repeats = n_repeats
        self.iteration = 0
        self.steps_in_iteration = 0
        self.csv_file = None
        self.csv_writer = None
        
        # Non-smart parallel tank
        self.ns_tank = None
        
        # Per-step metric accumulators (reset every iteration)
        self._reset_iteration_accumulators()
        
        # Short-interval accumulators (reset every short_report_interval)
        self._reset_short_accumulators()
        
        # Long-interval accumulators (reset every long_report_interval)
        self._reset_long_accumulators()
        
        # PPO cycle repeat state
        self.ppo_cycle_state = None  # Saved state for replay
        self.current_repeat = 0  # Current repeat count (0 = no repeat)
        self.total_repeats_done = 0  # Total repeats across all cycles
        self.top_temp_at_cycle_start = 0.0  # Top temp when cycle started
        self.repeat_0_line_printed = False  # Flag to prevent printing repeat 0 line twice
        self.repeat_0_torch_rng_state = None  # Torch RNG state at start of repeat 0 rollout
        self.repeat_0_np_rng_state = None  # Numpy RNG state at start of repeat 0 rollout
        self.repeat_0_py_rng_state = None  # Python RNG state at start of repeat 0 rollout
        
        # Saved events for repeat workaround
        self.saved_washer_load_hour = None  # Hour when washer loads in repeat 0
        self.saved_washer_load_day = None  # Day when washer loads in repeat 0
        self.saved_dishwasher_load_hour = None  # Hour when dishwasher loads in repeat 0
        self.saved_dishwasher_load_day = None  # Day when dishwasher loads in repeat 0
        self.saved_shower_events = []  # List of complete shower event dicts from repeat 0
        self.saved_ppo_cycle_events = {}  # All events (appliance loads and showers) from repeat 0
        
        # Category-specific cold event counts (for determining max repeats)
        self.washer_cold_event_count = 0
        self.dishwasher_cold_event_count = 0
        self.shower_cold_event_count = 0
        
        # Category-specific worst cold event tracking
        self.worst_washer_cold_type = 'none'
        self.worst_washer_cold_shortfall = 0.0
        self.worst_washer_cold_temp = 0.0
        self.worst_washer_cold_hour = 0
        self.worst_washer_cold_delay = 0
        
        self.worst_dishwasher_cold_type = 'none'
        self.worst_dishwasher_cold_shortfall = 0.0
        self.worst_dishwasher_cold_temp = 0.0
        self.worst_dishwasher_cold_hour = 0
        self.worst_dishwasher_cold_delay = 0
        
        self.worst_shower_cold_type = 'none'
        self.worst_shower_cold_shortfall = 0.0
        self.worst_shower_cold_temp = 0.0
        self.worst_shower_cold_hour = 0
        self.worst_shower_cold_delay = 0
        
        # Current priority group for cold event handling
        self.current_priority = 'none'  # 'none', 'shower', 'dishwasher', 'washer'
        
        # Metrics from repeat 0 (used for statistics)
        self.repeat_0_metrics = None
    
    def _make_empty_metrics(self):
        """Create a fresh empty metrics dict for accumulation."""
        return {
            'total_reward': 0.0,
            'total_steps': 0,
            'reward_energy': [],
            'reward_comfort': [],
            'reward_efficiency': [],
            'reward_appliances': [],
            'reward_scheduling': [],
            'reward_mixing_efficiency': [],
            'reward_vacation': [],
            'total_showers': 0,
            'cold_showers': 0,
            'shower_cold_temp_differences': [],
            'washer_starts': 0,
            'washer_loads': 0,
            'dishwasher_starts': 0,
            'dishwasher_loads': 0,
            'washer_cold_starts': 0,
            'dishwasher_cold_starts': 0,
            'washer_cold_temp_differences': [],
            'dishwasher_cold_temp_differences': [],
            'washer_missed_cycles': 0,
            'dishwasher_missed_cycles': 0,
            'washer_late_starts': 0,
            'dishwasher_late_starts': 0,
            'washer_delays': [],
            'dishwasher_delays': [],
            'washer_starts_optimal': 0,
            'washer_starts_suboptimal': 0,
            'dishwasher_starts_optimal': 0,
            'dishwasher_starts_suboptimal': 0,
            'washer_peak_starts': 0,
            'washer_offpeak_starts': 0,
            'dishwasher_peak_starts': 0,
            'dishwasher_offpeak_starts': 0,
            'washer_water_temps': [],
            'dishwasher_water_temps': [],
            'heating_counts': [0, 0, 0, 0, 0],
            'washer_delay_actions': 0,
            'dishwasher_delay_actions': 0,
            'total_actions': 0,
            'top_temps_non_vacation': [],
            'bottom_temps_non_vacation': [],
            'avg_tank_temps_non_vacation': [],
            'vacation_avg_temps': [],
            'vacation_days_hours': 0,
            'non_vacation_days_hours': 0,
            'hourly_costs_non_vacation': [],
            'hourly_costs_all_days': [],
            'hourly_costs_offpeak_non_vacation': [],
            'hourly_costs_peak_non_vacation': [],
            'external_air_temps': [],
            'days_of_year': [],
            # Vacation tracking
            'vacation_occurrences': 0,
            'tank_temps_at_vacation_start_hour': [],
            'tank_temps_7h_before_return': [],
            'tank_temps_at_return': [],
            'tank_temps_preheating_start': [],
            'tank_temps_preheating_end': [],
            'heating_levels_preheating': [],
            'heating_levels_rest_of_vacation': [],
            # Histograms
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
            # Non-smart metrics
            'ns_heating_counts': [0, 0, 0, 0, 0],
            'ns_hourly_costs_non_vacation': [],
            'ns_hourly_costs_all_days': [],
            'ns_hourly_costs_offpeak_non_vacation': [],
            'ns_hourly_costs_peak_non_vacation': [],
            'ns_top_temps_non_vacation': [],
            'ns_bottom_temps_non_vacation': [],
            'ns_avg_tank_temps_non_vacation': [],
            'ns_vacation_avg_temps': [],
            'ns_cold_showers': 0,
            'ns_total_showers': 0,
            'ns_shower_cold_temp_differences': [],
            'ns_washer_cold_starts': 0,
            'ns_washer_starts': 0,
            'ns_washer_cold_temp_differences': [],
            'ns_washer_water_temps': [],
            'ns_washer_starts_optimal': 0,
            'ns_washer_starts_suboptimal': 0,
            'ns_washer_peak_starts': 0,
            'ns_washer_offpeak_starts': 0,
            'ns_dishwasher_cold_starts': 0,
            'ns_dishwasher_starts': 0,
            'ns_dishwasher_cold_temp_differences': [],
            'ns_dishwasher_water_temps': [],
            'ns_dishwasher_starts_optimal': 0,
            'ns_dishwasher_starts_suboptimal': 0,
            'ns_dishwasher_peak_starts': 0,
            'ns_dishwasher_offpeak_starts': 0,
            # Simultaneous start tracking
            'simultaneous_start_days': 0,
            'both_loaded_days': 0,
            'dishwasher_before_washer_days': 0,
        }
    
    def _reset_iteration_accumulators(self):
        """Reset per-iteration accumulators."""
        self.iter_metrics = self._make_empty_metrics()
    
    def _reset_short_accumulators(self):
        """Reset short-interval accumulators."""
        self.short_metrics = self._make_empty_metrics()
        self.short_metrics_count = 0
    
    def _reset_long_accumulators(self):
        """Reset long-interval accumulators."""
        self.long_metrics = self._make_empty_metrics()
        self.long_metrics_count = 0


    # Fixed-length lists that must be element-wise summed (not concatenated)
    ELEMENTWISE_KEYS = {
        'heating_counts', 'ns_heating_counts',
        'shower_person0_histogram', 'shower_person1_histogram',
        'shower_person2_histogram', 'shower_person3_histogram',
        'washer_load_transition_histogram', 'washer_start_histogram',
        'dishwasher_load_transition_histogram', 'dishwasher_start_histogram',
        'top_temp_histogram', 'heating_action_histogram',
    }

    def _merge_metrics_into(self, target, source):
        """Merge source metrics into target (accumulate lists, sum counts)."""
        for key in source:
            if key not in target:
                continue
            sv = source[key]
            tv = target[key]
            if isinstance(sv, list) and isinstance(tv, list):
                if key in self.ELEMENTWISE_KEYS:
                    target[key] = [a + b for a, b in zip(tv, sv)]
                else:
                    target[key] = tv + sv  # concatenate variable-length lists
            elif isinstance(sv, (int, float)) and isinstance(tv, (int, float)):
                target[key] = tv + sv  # sum scalars
    
    def _derive_report_metrics(self, m):
        """Derive final report metrics dict from accumulated raw metrics."""
        total_steps = m['total_steps']
        non_vac_hours = m['non_vacation_days_hours']
        vac_hours = m['vacation_days_hours']
        non_vac_days = non_vac_hours / 24.0
        vac_days = vac_hours / 24.0
        total_days = non_vac_days + vac_days
        total_hours = non_vac_hours + vac_hours
        
        total_actions = m['total_actions']
        
        # Reward components (weighted per step)
        re = np.mean(m['reward_energy']) * 10.0 if m['reward_energy'] else 0
        rc = np.mean(m['reward_comfort']) * 2.0 if m['reward_comfort'] else 0
        ref = np.mean(m['reward_efficiency']) * 1.0 if m['reward_efficiency'] else 0
        ra = np.mean(m['reward_appliances']) * 0.5 if m['reward_appliances'] else 0
        rs = np.mean(m['reward_scheduling']) * 0.5 if m['reward_scheduling'] else 0
        rme = np.mean(m['reward_mixing_efficiency']) * 1.0 if m['reward_mixing_efficiency'] else 0
        rv = np.mean(m['reward_vacation']) * 2.0 if m['reward_vacation'] else 0
        
        # Episodes = total_hours / 192 (each episode is 192 steps = 8 days)
        num_episodes = max(1, total_hours / 192.0)
        
        heating_dist = [c / total_actions * 100 if total_actions > 0 else 0 for c in m['heating_counts']]
        ns_total_heating = sum(m['ns_heating_counts'])
        ns_heating_dist = [c / ns_total_heating * 100 if ns_total_heating > 0 else 0 for c in m['ns_heating_counts']]
        
        d = {
            'avg_reward_per_episode': m['total_reward'] / num_episodes,
            'avg_reward_per_step': m['total_reward'] / total_steps if total_steps > 0 else 0,
            'reward_energy_weighted': re,
            'reward_comfort_weighted': rc,
            'reward_efficiency_weighted': ref,
            'reward_appliances_weighted': ra,
            'reward_scheduling_weighted': rs,
            'reward_mixing_efficiency_weighted': rme,
            'reward_stability_weighted': rv,
            'avg_top_temperature': np.mean(m['top_temps_non_vacation']) if m['top_temps_non_vacation'] else 0,
            'avg_bottom_temperature': np.mean(m['bottom_temps_non_vacation']) if m['bottom_temps_non_vacation'] else 0,
            'avg_tank_temperature_non_vacation': np.mean(m['avg_tank_temps_non_vacation']) if m['avg_tank_temps_non_vacation'] else 0,
            'min_tank_temperature_vacation': min(m['vacation_avg_temps']) if m['vacation_avg_temps'] else 0,
            'avg_electrical_cost_per_day': (sum(m['hourly_costs_non_vacation']) / non_vac_days) if non_vac_days > 0 else 0,
            'avg_total_daily_cost_all_days': (sum(m['hourly_costs_all_days']) / total_days) if total_days > 0 else 0,
            'offpeak_cost_percentage': (sum(m['hourly_costs_offpeak_non_vacation']) / sum(m['hourly_costs_non_vacation']) * 100) if sum(m['hourly_costs_non_vacation']) > 0 else 0,
            'peak_cost_percentage': (sum(m['hourly_costs_peak_non_vacation']) / sum(m['hourly_costs_non_vacation']) * 100) if sum(m['hourly_costs_non_vacation']) > 0 else 0,
            'avg_external_air_temperature': np.mean(m['external_air_temps']) if m['external_air_temps'] else 0,
            'min_external_air_temperature': min(m['external_air_temps']) if m['external_air_temps'] else 0,
            'max_external_air_temperature': max(m['external_air_temps']) if m['external_air_temps'] else 0,
            'avg_daily_showers': (m['total_showers'] / total_days) if total_days > 0 else 0,
            'avg_daily_washer_loads': (m['washer_loads'] / total_days) if total_days > 0 else 0,
            'avg_daily_washer_starts': (m['washer_starts'] / total_days) if total_days > 0 else 0,
            'avg_daily_dishwasher_loads': (m['dishwasher_loads'] / total_days) if total_days > 0 else 0,
            'avg_daily_dishwasher_starts': (m['dishwasher_starts'] / total_days) if total_days > 0 else 0,
            'cold_shower_percentage': (m['cold_showers'] / m['total_showers'] * 100) if m['total_showers'] > 0 else 0,
            'avg_shower_cold_temp_difference': np.mean(m['shower_cold_temp_differences']) if m['shower_cold_temp_differences'] else 0,
            'worst_shower_cold_temp_difference': max(m['shower_cold_temp_differences']) if m['shower_cold_temp_differences'] else 0,
            'washer_cold_start_percentage': (m['washer_cold_starts'] / m['washer_starts'] * 100) if m['washer_starts'] > 0 else 0,
            'avg_washer_cold_temp_difference': np.mean(m['washer_cold_temp_differences']) if m['washer_cold_temp_differences'] else 0,
            'worst_washer_cold_temp_difference': max(m['washer_cold_temp_differences']) if m['washer_cold_temp_differences'] else 0,
            'dishwasher_cold_start_percentage': (m['dishwasher_cold_starts'] / m['dishwasher_starts'] * 100) if m['dishwasher_starts'] > 0 else 0,
            'avg_dishwasher_cold_temp_difference': np.mean(m['dishwasher_cold_temp_differences']) if m['dishwasher_cold_temp_differences'] else 0,
            'worst_dishwasher_cold_temp_difference': max(m['dishwasher_cold_temp_differences']) if m['dishwasher_cold_temp_differences'] else 0,
            'washer_late_percentage': (m['washer_late_starts'] / m['washer_loads'] * 100) if m['washer_loads'] > 0 else 0,
            'dishwasher_late_percentage': (m['dishwasher_late_starts'] / m['dishwasher_loads'] * 100) if m['dishwasher_loads'] > 0 else 0,
            'washer_missed_cycles': m['washer_missed_cycles'],
            'dishwasher_missed_cycles': m['dishwasher_missed_cycles'],
            'total_showers': m['total_showers'],
            'total_cold_showers': m['cold_showers'],
            'total_washer_starts': m['washer_starts'],
            'total_dishwasher_starts': m['dishwasher_starts'],
            'heating_distribution': heating_dist,
            'washer_delay_action_percentage': m['washer_delay_actions'] / total_actions * 100 if total_actions > 0 else 0,
            'dishwasher_delay_action_percentage': m['dishwasher_delay_actions'] / total_actions * 100 if total_actions > 0 else 0,
            'avg_washer_delay_hours': np.mean(m['washer_delays']) if m['washer_delays'] else 0,
            'avg_dishwasher_delay_hours': np.mean(m['dishwasher_delays']) if m['dishwasher_delays'] else 0,
            'simultaneous_start_percentage': (m['simultaneous_start_days'] / m['both_loaded_days'] * 100) if m['both_loaded_days'] > 0 else 0,
            'dishwasher_before_washer_percentage': (m['dishwasher_before_washer_days'] / m['both_loaded_days'] * 100) if m['both_loaded_days'] > 0 else 0,
            'washer_optimal_timing_percentage': (m['washer_starts_optimal'] / m['washer_starts'] * 100) if m['washer_starts'] > 0 else 0,
            'dishwasher_optimal_timing_percentage': (m['dishwasher_starts_optimal'] / m['dishwasher_starts'] * 100) if m['dishwasher_starts'] > 0 else 0,
            'washer_peak_percentage': (m['washer_peak_starts'] / (m['washer_peak_starts'] + m['washer_offpeak_starts']) * 100) if (m['washer_peak_starts'] + m['washer_offpeak_starts']) > 0 else 0,
            'dishwasher_peak_percentage': (m['dishwasher_peak_starts'] / (m['dishwasher_peak_starts'] + m['dishwasher_offpeak_starts']) * 100) if (m['dishwasher_peak_starts'] + m['dishwasher_offpeak_starts']) > 0 else 0,
            'avg_washer_water_temp': np.mean(m['washer_water_temps']) if m['washer_water_temps'] else 0,
            'avg_washer_cold_temp_difference': np.mean(m['washer_cold_temp_differences']) if m['washer_cold_temp_differences'] else 0,
            'avg_dishwasher_water_temp': np.mean(m['dishwasher_water_temps']) if m['dishwasher_water_temps'] else 0,
            'avg_dishwasher_cold_temp_difference': np.mean(m['dishwasher_cold_temp_differences']) if m['dishwasher_cold_temp_differences'] else 0,
            'avg_day_of_year': np.mean(m['days_of_year']) if m['days_of_year'] else 1,
            'min_day_of_year': min(m['days_of_year']) if m['days_of_year'] else 1,
            'max_day_of_year': max(m['days_of_year']) if m['days_of_year'] else 1,
            'vacation_days': vac_days,
            'non_vacation_days': non_vac_days,
            'total_days': total_days,
            # Vacation preheating
            'vacation_occurrences': m['vacation_occurrences'],
            'tank_temps_at_vacation_start_hour': m['tank_temps_at_vacation_start_hour'],
            'tank_temps_7h_before_return': m['tank_temps_7h_before_return'],
            'tank_temps_at_return': m['tank_temps_at_return'],
            'tank_temps_preheating_start': m['tank_temps_preheating_start'],
            'tank_temps_preheating_end': m['tank_temps_preheating_end'],
            'heating_levels_preheating': m['heating_levels_preheating'],
            'heating_levels_rest_of_vacation': m['heating_levels_rest_of_vacation'],
            # Histograms
            'shower_person0_histogram': m['shower_person0_histogram'],
            'shower_person1_histogram': m['shower_person1_histogram'],
            'shower_person2_histogram': m['shower_person2_histogram'],
            'shower_person3_histogram': m['shower_person3_histogram'],
            'washer_load_transition_histogram': m['washer_load_transition_histogram'],
            'washer_start_histogram': m['washer_start_histogram'],
            'dishwasher_load_transition_histogram': m['dishwasher_load_transition_histogram'],
            'dishwasher_start_histogram': m['dishwasher_start_histogram'],
            'top_temp_histogram': m['top_temp_histogram'],
            'heating_action_histogram': m['heating_action_histogram'],
            # Non-smart
            'ns_avg_electrical_cost_per_day': (sum(m['ns_hourly_costs_non_vacation']) / non_vac_days) if non_vac_days > 0 else 0,
            'ns_avg_total_daily_cost_all_days': (sum(m['ns_hourly_costs_all_days']) / total_days) if total_days > 0 else 0,
            'ns_offpeak_cost_percentage': (sum(m['ns_hourly_costs_offpeak_non_vacation']) / sum(m['ns_hourly_costs_non_vacation']) * 100) if sum(m['ns_hourly_costs_non_vacation']) > 0 else 0,
            'ns_peak_cost_percentage': (sum(m['ns_hourly_costs_peak_non_vacation']) / sum(m['ns_hourly_costs_non_vacation']) * 100) if sum(m['ns_hourly_costs_non_vacation']) > 0 else 0,
            'ns_heating_distribution': ns_heating_dist,
            'ns_avg_top_temperature': np.mean(m['ns_top_temps_non_vacation']) if m['ns_top_temps_non_vacation'] else 0,
            'ns_avg_bottom_temperature': np.mean(m['ns_bottom_temps_non_vacation']) if m['ns_bottom_temps_non_vacation'] else 0,
            'ns_avg_tank_temperature_non_vacation': np.mean(m['ns_avg_tank_temps_non_vacation']) if m['ns_avg_tank_temps_non_vacation'] else 0,
            'ns_min_tank_temperature_vacation': min(m['ns_vacation_avg_temps']) if m['ns_vacation_avg_temps'] else 0,
            'ns_cold_shower_percentage': (m['ns_cold_showers'] / m['ns_total_showers'] * 100) if m['ns_total_showers'] > 0 else 0,
            'ns_avg_shower_cold_temp_difference': np.mean(m['ns_shower_cold_temp_differences']) if m['ns_shower_cold_temp_differences'] else 0,
            'ns_worst_shower_cold_temp_difference': max(m['ns_shower_cold_temp_differences']) if m['ns_shower_cold_temp_differences'] else 0,
            'ns_total_showers': m['ns_total_showers'],
            'ns_total_cold_showers': m['ns_cold_showers'],
            'ns_washer_cold_start_percentage': (m['ns_washer_cold_starts'] / m['ns_washer_starts'] * 100) if m['ns_washer_starts'] > 0 else 0,
            'ns_avg_washer_water_temp': np.mean(m['ns_washer_water_temps']) if m['ns_washer_water_temps'] else 0,
            'ns_avg_washer_cold_temp_difference': np.mean(m['ns_washer_cold_temp_differences']) if m['ns_washer_cold_temp_differences'] else 0,
            'ns_worst_washer_cold_temp_difference': max(m['ns_washer_cold_temp_differences']) if m['ns_washer_cold_temp_differences'] else 0,
            'ns_washer_optimal_timing_percentage': (m['ns_washer_starts_optimal'] / m['ns_washer_starts'] * 100) if m['ns_washer_starts'] > 0 else 0,
            'ns_washer_peak_percentage': (m['ns_washer_peak_starts'] / (m['ns_washer_peak_starts'] + m['ns_washer_offpeak_starts']) * 100) if (m['ns_washer_peak_starts'] + m['ns_washer_offpeak_starts']) > 0 else 0,
            'ns_total_washer_starts': m['ns_washer_starts'],
            'ns_dishwasher_cold_start_percentage': (m['ns_dishwasher_cold_starts'] / m['ns_dishwasher_starts'] * 100) if m['ns_dishwasher_starts'] > 0 else 0,
            'ns_avg_dishwasher_water_temp': np.mean(m['ns_dishwasher_water_temps']) if m['ns_dishwasher_water_temps'] else 0,
            'ns_avg_dishwasher_cold_temp_difference': np.mean(m['ns_dishwasher_cold_temp_differences']) if m['ns_dishwasher_cold_temp_differences'] else 0,
            'ns_worst_dishwasher_cold_temp_difference': max(m['ns_dishwasher_cold_temp_differences']) if m['ns_dishwasher_cold_temp_differences'] else 0,
            'ns_dishwasher_optimal_timing_percentage': (m['ns_dishwasher_starts_optimal'] / m['ns_dishwasher_starts'] * 100) if m['ns_dishwasher_starts'] > 0 else 0,
            'ns_dishwasher_peak_percentage': (m['ns_dishwasher_peak_starts'] / (m['ns_dishwasher_peak_starts'] + m['ns_dishwasher_offpeak_starts']) * 100) if (m['ns_dishwasher_peak_starts'] + m['ns_dishwasher_offpeak_starts']) > 0 else 0,
            'ns_total_dishwasher_starts': m['ns_dishwasher_starts'],
        }
        return d

    def _on_training_start(self) -> None:
        """Initialize CSV file and non-smart tank."""
        # Initialize non-smart tank synced with smart system
        env = self.training_env.envs[0]
        while hasattr(env, 'env'):
            env = env.env
        self.ns_tank = NonSmartTank(initial_temp=45.0, thr_normal=self.thr_normal, thr_vacation=self.thr_vacation)
        self.ns_tank.layer_temps = env.layer_temps.copy()
        
        # Track simultaneous start state across steps
        self._prev_sim_start_days = 0
        self._prev_both_loaded_days = 0
        self._prev_dw_before_w_days = 0
        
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
            'washer_cold_start_percentage', 'dishwasher_cold_start_percentage', 'washer_late_percentage', 'dishwasher_late_percentage',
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
            'washer_late_starts', 'dishwasher_late_starts',
            'vacation_occurrences', 'avg_tank_temp_7h_before_return', 'avg_tank_temp_at_return', 'avg_tank_temp_at_vacation_start', 'avg_heating_preheating', 'avg_heating_rest_of_vacation',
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

    def _on_rollout_start(self) -> None:
        """Called at the start of each rollout.
        
        For repeat 0: save the RNG state.
        For repeats: always restore RNG so the only variable is the policy weights.
        - LR=0  → weights unchanged + same RNG = identical actions (determinism proof)
        - Small LR → weights barely changed + same RNG = mostly same actions
        - Large LR → weights changed + same RNG = different actions (learning)
        """
        if self.current_repeat == 0:
            # Repeat 0: save RNG states so we can replay from the same random point
            self.repeat_0_torch_rng_state = torch.random.get_rng_state().clone()
            self.repeat_0_np_rng_state = np.random.get_state()
            self.repeat_0_py_rng_state = random.getstate()
        else:
            # Repeats: always restore RNG so the only difference is the updated weights
            if hasattr(self, 'repeat_0_torch_rng_state'):
                torch.random.set_rng_state(self.repeat_0_torch_rng_state.clone())
                np.random.set_state(self.repeat_0_np_rng_state)
                random.setstate(self.repeat_0_py_rng_state)

    def _on_step(self) -> bool:
        """Called every training step. Collect metrics from info dict."""
        # Stop training if we've reached the target number of iterations
        if self.iteration >= self.num_iterations:
            return False
        
        # Get info from the most recent step
        info = self.locals.get('infos', [{}])[0]
        obs = self.locals.get('new_obs', None)
        action = self.locals.get('actions', [[0,0,0]])[0]
        reward = self.locals.get('rewards', [0])[0]
        
        # Unwrap env to get raw env
        env = self.training_env.envs[0]
        while hasattr(env, 'env'):
            env = env.env
        
        self.steps_in_iteration += 1
        
        # SKIP all metrics collection and non-smart tank simulation during repeats.
        # Only the first pass (repeat 0) of each PPO cycle should contribute to stats.
        if self.current_repeat > 0:
            return True
        
        hour_of_day = info.get('hour_of_day', 0)
        is_vacation = info.get('vacation_mode', False)
        hours_until_return = info.get('hours_until_return', -1)
        top_temp = info.get('top_tank_temp', 0)
        bottom_temp = info.get('bottom_tank_temp', 0)
        avg_tank_temp = info.get('avg_tank_temp', 0)
        heating_action = info.get('heating_action_applied', action[0])
        electricity_price = info.get('electricity_price', 0.24)
        day_of_year = info.get('day_of_year', 1)
        
        # Accumulate into iteration metrics
        m = self.iter_metrics
        m['total_reward'] += float(reward)
        m['total_steps'] += 1
        m['total_actions'] += 1
        m['days_of_year'].append(int(day_of_year))
        
        # Reward components
        rc = info.get('reward_components', {})
        if rc:
            m['reward_energy'].append(rc.get('energy', 0))
            m['reward_comfort'].append(rc.get('comfort', 0))
            m['reward_efficiency'].append(rc.get('efficiency', 0))
            m['reward_appliances'].append(rc.get('appliances', 0))
            m['reward_scheduling'].append(rc.get('scheduling', 0))
            m['reward_mixing_efficiency'].append(rc.get('mixing_efficiency', 0))
            m['reward_vacation'].append(rc.get('vacation', 0))
        
        # Heating distribution
        m['heating_counts'][heating_action] += 1
        
        # Delay actions
        if action[1] > 1:
            m['washer_delay_actions'] += 1
        if action[2] > 1:
            m['dishwasher_delay_actions'] += 1
        
        # Histograms
        m['top_temp_histogram'][hour_of_day] += float(top_temp)
        heating_contribution = heating_action / 4.0
        m['heating_action_histogram'][hour_of_day] += heating_contribution
        
        # Calculate hourly cost
        power_levels = [0, 1000, 2000, 3000, 4000]
        power_watts = power_levels[heating_action]
        energy_kwh = power_watts / 1000.0 * 1.0
        hourly_cost = energy_kwh * electricity_price
        m['hourly_costs_all_days'].append(float(hourly_cost))
        
        # Vacation tracking
        if is_vacation:
            m['vacation_days_hours'] += 1
            m['vacation_avg_temps'].append(float(avg_tank_temp))
            
            if info.get('vacation_just_started', False):
                m['vacation_occurrences'] += 1
                m['tank_temps_at_vacation_start_hour'].append(float(top_temp))
            
            if 0 < hours_until_return <= 12:
                if hours_until_return == 12:
                    m['tank_temps_preheating_start'].append(float(top_temp))
                m['tank_temps_7h_before_return'].append(float(top_temp))
                m['heating_levels_preheating'].append(float(heating_action))
            
            if hours_until_return > 6:
                m['heating_levels_rest_of_vacation'].append(float(heating_action))
            
            if info.get('vacation_just_ended', False):
                m['tank_temps_preheating_end'].append(float(top_temp))
                m['tank_temps_at_return'].append(float(top_temp))
        else:
            m['non_vacation_days_hours'] += 1
            m['top_temps_non_vacation'].append(float(top_temp))
            m['bottom_temps_non_vacation'].append(float(bottom_temp))
            m['avg_tank_temps_non_vacation'].append(float(avg_tank_temp))
            m['hourly_costs_non_vacation'].append(float(hourly_cost))
            
            if electricity_price <= 0.24:
                m['hourly_costs_offpeak_non_vacation'].append(float(hourly_cost))
            else:
                m['hourly_costs_peak_non_vacation'].append(float(hourly_cost))
            
            m['external_air_temps'].append(float(info.get('ambient_temp', 15.0)))
            
            # Shower events (only count during repeat 0, not during repeats)
            shower_events = info.get('shower_events', [])
            if getattr(env, 'replay_repeat_count', 0) == 0:
                for event in shower_events:
                    m['total_showers'] += 1
                    actual_temp = event.get('actual_temp', 0)
                    desired_temp = event.get('desired_temp', 40)
                    person_id = event.get('person_id', 0)
                    
                    if person_id < 4:
                        m[f'shower_person{person_id}_histogram'][hour_of_day] += 1.0
                    
                    if actual_temp < desired_temp:
                        m['cold_showers'] += 1
                        m['shower_cold_temp_differences'].append(desired_temp - actual_temp)
            
            # Washer load transitions (only count during repeat 0, not during repeats)
            if info.get('washer_load_transition', False) and getattr(env, 'replay_repeat_count', 0) == 0:
                m['washer_loads'] += 1
                transition_hour = info.get('washer_load_transition_hour', hour_of_day)
                m['washer_load_transition_histogram'][transition_hour] += 1.0
            if info.get('dishwasher_load_transition', False) and getattr(env, 'replay_repeat_count', 0) == 0:
                m['dishwasher_loads'] += 1
                transition_hour = info.get('dishwasher_load_transition_hour', hour_of_day)
                m['dishwasher_load_transition_histogram'][transition_hour] += 1.0
            
            # Washer starts (only count during repeat 0, not during repeats)
            if info.get('washer_started', False) and getattr(env, 'replay_repeat_count', 0) == 0:
                m['washer_starts'] += 1
                m['washer_start_histogram'][hour_of_day] += 1.0
                washer_water_temp = info.get('washer_water_temp', top_temp)
                m['washer_water_temps'].append(washer_water_temp)
                if washer_water_temp < 54.0:
                    m['washer_cold_starts'] += 1
                    m['washer_cold_temp_differences'].append(54.0 - washer_water_temp)
                else:
                    m['washer_cold_temp_differences'].append(0.0)
                
                washer_delay = info.get('washer_delay_hours', 0)
                if washer_delay > 0:
                    m['washer_delays'].append(washer_delay)
                if washer_delay >= 4:
                    m['washer_late_starts'] += 1
                
                if 22 <= hour_of_day or hour_of_day < 4:
                    m['washer_starts_optimal'] += 1
                else:
                    m['washer_starts_suboptimal'] += 1
                if 4 <= hour_of_day < 10:
                    m['washer_peak_starts'] += 1
                else:
                    m['washer_offpeak_starts'] += 1
            
            # Dishwasher starts (only count during repeat 0, not during repeats)
            if info.get('dishwasher_started', False) and getattr(env, 'replay_repeat_count', 0) == 0:
                m['dishwasher_starts'] += 1
                m['dishwasher_start_histogram'][hour_of_day] += 1.0
                dw_water_temp = info.get('dishwasher_water_temp', top_temp)
                m['dishwasher_water_temps'].append(dw_water_temp)
                if dw_water_temp < 49.0:
                    m['dishwasher_cold_starts'] += 1
                    m['dishwasher_cold_temp_differences'].append(49.0 - dw_water_temp)
                else:
                    m['dishwasher_cold_temp_differences'].append(0.0)
                
                dw_delay = info.get('dishwasher_delay_hours', 0)
                if dw_delay > 0:
                    m['dishwasher_delays'].append(dw_delay)
                if dw_delay >= 4:
                    m['dishwasher_late_starts'] += 1
                
                if 0 <= hour_of_day < 4:
                    m['dishwasher_starts_optimal'] += 1
                else:
                    m['dishwasher_starts_suboptimal'] += 1
                if 4 <= hour_of_day < 10:
                    m['dishwasher_peak_starts'] += 1
                else:
                    m['dishwasher_offpeak_starts'] += 1
        
        # ============================================================
        # NON-SMART PARALLEL TANK SIMULATION
        # ============================================================
        ambient_temp = info.get('ambient_temp', 15.0)
        inlet_temp = info.get('inlet_water_temp', 15.0)
        shower_events = info.get('shower_events', [])
        ns_shower_usage = sum(event.get('hot_water_used', event.get('water_used', 40)) for event in shower_events)
        washer_load_transition = info.get('washer_load_transition', False)
        dishwasher_load_transition = info.get('dishwasher_load_transition', False)
        
        # Estimate vacation duration from hours_until_return
        vacation_duration = hours_until_return / 24.0 if hours_until_return > 0 else 0
        
        ns_result = self.ns_tank.step(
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
        
        m['ns_heating_counts'][ns_result['heating_action']] += 1
        
        if not is_vacation:
            m['ns_top_temps_non_vacation'].append(ns_result['top_temp'])
            m['ns_bottom_temps_non_vacation'].append(ns_result['bottom_temp'])
            m['ns_avg_tank_temps_non_vacation'].append(ns_result['avg_temp'])
            m['ns_hourly_costs_non_vacation'].append(ns_result['hourly_cost'])
            m['ns_hourly_costs_all_days'].append(ns_result['hourly_cost'])
            
            if ns_result['is_offpeak']:
                m['ns_hourly_costs_offpeak_non_vacation'].append(ns_result['hourly_cost'])
            else:
                m['ns_hourly_costs_peak_non_vacation'].append(ns_result['hourly_cost'])
            
            # Non-smart shower comfort
            for event in shower_events:
                m['ns_total_showers'] += 1
                desired_temp = event.get('desired_temp', 40)
                ns_actual_temp = ns_result['shower_water_temp']
                if ns_actual_temp < desired_temp:
                    m['ns_cold_showers'] += 1
                    m['ns_shower_cold_temp_differences'].append(desired_temp - ns_actual_temp)
            
            # Non-smart washer
            if ns_result['washer_started']:
                m['ns_washer_starts'] += 1
                ns_w_temp = ns_result['washer_water_temp']
                m['ns_washer_water_temps'].append(ns_w_temp)
                if ns_w_temp < 54.0:
                    m['ns_washer_cold_starts'] += 1
                    m['ns_washer_cold_temp_differences'].append(54.0 - ns_w_temp)
                if 22 <= hour_of_day or hour_of_day < 4:
                    m['ns_washer_starts_optimal'] += 1
                else:
                    m['ns_washer_starts_suboptimal'] += 1
                if 4 <= hour_of_day < 10:
                    m['ns_washer_peak_starts'] += 1
                else:
                    m['ns_washer_offpeak_starts'] += 1
            
            # Non-smart dishwasher
            if ns_result['dishwasher_started']:
                m['ns_dishwasher_starts'] += 1
                ns_dw_temp = ns_result['dishwasher_water_temp']
                m['ns_dishwasher_water_temps'].append(ns_dw_temp)
                if ns_dw_temp < 49.0:
                    m['ns_dishwasher_cold_starts'] += 1
                    m['ns_dishwasher_cold_temp_differences'].append(49.0 - ns_dw_temp)
                if 0 <= hour_of_day < 4:
                    m['ns_dishwasher_starts_optimal'] += 1
                else:
                    m['ns_dishwasher_starts_suboptimal'] += 1
                if 4 <= hour_of_day < 10:
                    m['ns_dishwasher_peak_starts'] += 1
                else:
                    m['ns_dishwasher_offpeak_starts'] += 1
        else:
            m['ns_vacation_avg_temps'].append(ns_result['avg_temp'])
            m['ns_hourly_costs_all_days'].append(ns_result['hourly_cost'])
        
        return True

    def _on_rollout_end(self) -> None:
        """Called at the end of a PPO rollout (every 192 steps = 8 days = 1 iteration).
        Handles PPO cycle repeats when cold events occur."""
        env = self.training_env.envs[0]
        while hasattr(env, 'env'):
            env = env.env
        
        # Save category-specific worst cold event info from this rollout
        if hasattr(env, 'worst_washer_cold_type'):
            self.worst_washer_cold_type = env.worst_washer_cold_type
            self.worst_washer_cold_shortfall = env.worst_washer_cold_shortfall
            self.worst_washer_cold_temp = env.worst_washer_cold_temp
            self.worst_washer_cold_hour = env.worst_washer_cold_hour
            self.worst_washer_cold_delay = env.worst_washer_cold_delay if hasattr(env, 'worst_washer_cold_delay') else 0
        else:
            self.worst_washer_cold_type = 'none'
            self.worst_washer_cold_shortfall = 0.0
            self.worst_washer_cold_temp = 0.0
            self.worst_washer_cold_hour = 0
            self.worst_washer_cold_delay = 0
        
        if hasattr(env, 'worst_dishwasher_cold_type'):
            self.worst_dishwasher_cold_type = env.worst_dishwasher_cold_type
            self.worst_dishwasher_cold_shortfall = env.worst_dishwasher_cold_shortfall
            self.worst_dishwasher_cold_temp = env.worst_dishwasher_cold_temp
            self.worst_dishwasher_cold_hour = env.worst_dishwasher_cold_hour
            self.worst_dishwasher_cold_delay = env.worst_dishwasher_cold_delay if hasattr(env, 'worst_dishwasher_cold_delay') else 0
        else:
            self.worst_dishwasher_cold_type = 'none'
            self.worst_dishwasher_cold_shortfall = 0.0
            self.worst_dishwasher_cold_temp = 0.0
            self.worst_dishwasher_cold_hour = 0
            self.worst_dishwasher_cold_delay = 0
        
        if hasattr(env, 'worst_shower_cold_type'):
            self.worst_shower_cold_type = env.worst_shower_cold_type
            self.worst_shower_cold_shortfall = env.worst_shower_cold_shortfall
            self.worst_shower_cold_temp = env.worst_shower_cold_temp
            self.worst_shower_cold_hour = env.worst_shower_cold_hour
            self.worst_shower_cold_delay = env.worst_shower_cold_delay if hasattr(env, 'worst_shower_cold_delay') else 0
        else:
            self.worst_shower_cold_type = 'none'
            self.worst_shower_cold_shortfall = 0.0
            self.worst_shower_cold_temp = 0.0
            self.worst_shower_cold_hour = 0
            self.worst_shower_cold_delay = 0
        
        # Check if a cold event occurred in this PPO rollout (persistent state)
        cold_event = env.cold_event_in_ppo_rollout if hasattr(env, 'cold_event_in_ppo_rollout') else False
        
        # Count cold events by category (for determining max repeats)
        # These flags are set during the rollout and persist until reset
        washer_cold = env.washer_cold_event_in_ppo_rollout if hasattr(env, 'washer_cold_event_in_ppo_rollout') else False
        dishwasher_cold = env.dishwasher_cold_event_in_ppo_rollout if hasattr(env, 'dishwasher_cold_event_in_ppo_rollout') else False
        shower_cold = env.cold_shower_in_ppo_rollout if hasattr(env, 'cold_shower_in_ppo_rollout') else False
        
        # Update category-specific counts
        if washer_cold:
            self.washer_cold_event_count += 1
        if dishwasher_cold:
            self.dishwasher_cold_event_count += 1
        if shower_cold:
            self.shower_cold_event_count += 1
        
        # Determine the current priority's shortfall for threshold check
        def _get_priority_shortfall():
            if self.current_priority == 'shower':
                return self.worst_shower_cold_shortfall
            elif self.current_priority == 'dishwasher':
                return self.worst_dishwasher_cold_shortfall
            elif self.current_priority == 'washer':
                return self.worst_washer_cold_shortfall
            return 0.0
        
        # Helper to build print info for a given category
        def _category_print_info(cat):
            if cat == 'shower':
                return ('shower', '-', '-',
                        self.worst_shower_cold_temp,
                        (self.worst_shower_cold_hour // 24) % 8,
                        self.worst_shower_cold_hour % 24,
                        self.worst_shower_cold_shortfall)
            elif cat == 'dishwasher':
                h = self.worst_dishwasher_cold_hour % 24
                lh = (h - self.worst_dishwasher_cold_delay) % 24
                return ('dishwasher', str(self.worst_dishwasher_cold_delay), str(lh),
                        self.worst_dishwasher_cold_temp,
                        (self.worst_dishwasher_cold_hour // 24) % 8,
                        h, self.worst_dishwasher_cold_shortfall)
            elif cat == 'washer':
                h = self.worst_washer_cold_hour % 24
                lh = (h - self.worst_washer_cold_delay) % 24
                return ('washer', str(self.worst_washer_cold_delay), str(lh),
                        self.worst_washer_cold_temp,
                        (self.worst_washer_cold_hour // 24) % 8,
                        h, self.worst_washer_cold_shortfall)
            return ('none', '-', '-', np.mean(env.layer_temps[-2:]), 0, 0, 0.0)
        
        # Calculate max_repeats based on cold event category (priority: shower > dishwasher > washer)
        # Multipliers: shower=100x, dishwasher=2x, washer=1x of n_repeats
        # At repeat 0: set priority based on which cold events exist (shower > dishwasher > washer)
        # On subsequent repeats: if the current priority's cold event is solved, cascade down.
        # If current_repeat already exceeds the new category's max, stop immediately.
        if self.current_repeat == 0:
            if shower_cold:
                self.max_repeats = 100 * self.n_repeats
                self.current_priority = 'shower'
            elif dishwasher_cold:
                self.max_repeats = 2 * self.n_repeats
                self.current_priority = 'dishwasher'
            elif washer_cold:
                self.max_repeats = self.n_repeats
                self.current_priority = 'washer'
            else:
                self.max_repeats = self.n_repeats
                self.current_priority = 'none'
        else:
            # Check if the current priority's cold event was solved in this repeat
            priority_solved = False
            if self.current_priority == 'shower' and not shower_cold:
                priority_solved = True
            elif self.current_priority == 'dishwasher' and not dishwasher_cold:
                priority_solved = True
            elif self.current_priority == 'washer' and not washer_cold:
                priority_solved = True
            
            if priority_solved:
                # Cascade to next lower priority that still has a cold event
                if self.current_priority == 'shower' and dishwasher_cold:
                    self.max_repeats = 2 * self.n_repeats
                    self.current_priority = 'dishwasher'
                elif self.current_priority in ('shower', 'dishwasher') and washer_cold:
                    self.max_repeats = self.n_repeats
                    self.current_priority = 'washer'
                else:
                    # All solved — set max_repeats to 0 so we stop immediately
                    self.max_repeats = 0

        
        # If cold event and repeats enabled, replay this cycle
        # Only trigger repeat if the current priority's shortfall is >= 1.0°C
        priority_shortfall = _get_priority_shortfall()
        if cold_event and self.n_repeats > 0 and self.current_repeat < self.max_repeats and priority_shortfall >= 1.0:
            # Print the ACTUAL result of the just-completed repeat using current priority's data
            issue, delay_str, load_hour_str, temp_to_show, day_of_iteration, hour_of_day, shortfall = _category_print_info(self.current_priority)
            
            if issue != 'none':
                issue_delay_str = f"[{issue}, {delay_str}]"
                hour_shortfall_str = f"day {day_of_iteration}, hour {hour_of_day:2d}, shortfall {shortfall:4.1f}°C, load_hour {load_hour_str},"
            else:
                issue_delay_str = "[Cold event]"
                hour_shortfall_str = "day  ?, hour  ?, shortfall   ? °C, load_hour  ?,"
            
            # Print the line for the repeat that just completed (current_repeat)
            print(f"Iteration {self.iteration:4d}/{self.num_iterations} {issue_delay_str}, {hour_shortfall_str} top temp {temp_to_show:.1f}°C, repeat {self.current_repeat}", flush=True)
            self.repeat_0_line_printed = True  # Flag to prevent printing repeat 0 again at the end
            
            # If this is the first repeat (repeat 1), save the load hours and shower events from repeat 0 BEFORE restoring
            # At this point, repeat 0 has just completed and we have the load hours
            if self.current_repeat == 0:
                # Save all event timings from repeat 0 for deterministic replay
                if hasattr(env, 'ppo_cycle_event_timings'):
                    self.saved_ppo_cycle_events = dict(env.ppo_cycle_event_timings)
            
            # Run the same PPO cycle again with updated model weights
            # The model will be updated after this rollout ends
            
            self.current_repeat += 1
            self.total_repeats_done += 1
            self.steps_in_iteration = 0  # Reset step counter for new repeat
            
            # CRITICAL: Reset iteration metrics for the new repeat
            # We only want to count events from REPEAT 0 (the original outcome before learning)
            # not accumulate across all repeats
            if self.current_repeat == 1:
                # Save repeat 0 metrics before resetting
                self.repeat_0_metrics = dict(self.iter_metrics)
                # Save the end-of-repeat-0 env state so we can restore it after all
                # repeats, making the next iteration start as if repeats never happened.
                self._end_of_repeat0_layer_temps = env.layer_temps.copy()
                self._end_of_repeat0_state = {
                    'current_step': env.current_step,
                    'hour_of_day': env.hour_of_day,
                    'day_of_week': env.day_of_week,
                    'day_of_year': env.day_of_year,
                    'year': env.year,
                    'ppo_cycle_day': env.ppo_cycle_day,
                    'ambient_temp': env.ambient_temp,
                    'inlet_water_temp': env.inlet_water_temp,
                    'daily_avg_temp': env.daily_avg_temp,
                    'vacation_mode': env.vacation_mode,
                    'vacation_type': env.vacation_type,
                    'hours_until_return': env.hours_until_return,
                    'vacation_just_started': env.vacation_just_started,
                    'vacation_just_ended': env.vacation_just_ended,
                    '_prev_vacation_mode': env._prev_vacation_mode,
                    'people_state': {pid: dict(env.people_state[pid]) for pid in range(env.num_people)},
                    'washer_loaded': env.washer_loaded,
                    'washer_running': env.washer_running,
                    'washer_hours_loaded': env.washer_hours_loaded,
                    'washer_time_remaining': env.washer_time_remaining,
                    'washer_scheduled_delay': env.washer_scheduled_delay,
                    'washer_delay_set_this_step': env.washer_delay_set_this_step,
                    'washer_frozen_delay': env.washer_frozen_delay,
                    'washer_cooldown_hours': env.washer_cooldown_hours,
                    'washer_cycle_completed_yesterday': env.washer_cycle_completed_yesterday,
                    'washer_load_price': env.washer_load_price,
                    'washer_load_hour': env.washer_load_hour,
                    'washer_started_before_peak': env.washer_started_before_peak,
                    'washer_loaded_today': env.washer_loaded_today,
                    'dishwasher_loaded': env.dishwasher_loaded,
                    'dishwasher_running': env.dishwasher_running,
                    'dishwasher_hours_loaded': env.dishwasher_hours_loaded,
                    'dishwasher_time_remaining': env.dishwasher_time_remaining,
                    'dishwasher_scheduled_delay': env.dishwasher_scheduled_delay,
                    'dishwasher_delay_set_this_step': env.dishwasher_delay_set_this_step,
                    'dishwasher_frozen_delay': env.dishwasher_frozen_delay,
                    'dishwasher_cooldown_hours': env.dishwasher_cooldown_hours,
                    'dishwasher_cycle_completed_yesterday': env.dishwasher_cycle_completed_yesterday,
                    'dishwasher_load_price': env.dishwasher_load_price,
                    'dishwasher_load_hour': env.dishwasher_load_hour,
                    'dishwasher_started_before_peak': env.dishwasher_started_before_peak,
                    'dishwasher_loaded_today': env.dishwasher_loaded_today,
                    'simultaneous_start_today': env.simultaneous_start_today,
                    'washer_started_today': env.washer_started_today,
                    'dishwasher_started_today': env.dishwasher_started_today,
                    'washer_start_hour_today': env.washer_start_hour_today,
                    'dishwasher_start_hour_today': env.dishwasher_start_hour_today,
                    'prev_washer_loaded': env.prev_washer_loaded,
                    'prev_dishwasher_loaded': env.prev_dishwasher_loaded,
                    'washer_loaded_yesterday': getattr(env, 'washer_loaded_yesterday', False),
                    'dishwasher_loaded_yesterday': getattr(env, 'dishwasher_loaded_yesterday', False),
                    'shower_taken_yesterday': {pid: env.people_state[pid].get('shower_taken_yesterday', False) for pid in range(env.num_people)},
                    'deferred_showers': dict(env.deferred_showers) if hasattr(env, 'deferred_showers') else {},
                    'temp_model_current_day': env.temp_model.current_day,
                    'temp_model_daily_avg_temp': env.temp_model.daily_avg_temp,
                    'daily_cost_accumulator': env.daily_cost_accumulator,
                }
            self._reset_iteration_accumulators()
            
            # Restore state and replay
            env.restore_ppo_snapshot()
            env.replay_repeat_count = self.current_repeat
            # Reset temperature tracking for new repeat
            env.current_repeat_temperatures = []
            
            # Set flag if we're repeating due to shower cold event
            env.in_repeat_due_to_shower = (self.current_priority == 'shower')
            
            # CRITICAL: Set in_replay IMMEDIATELY after restore so the very first step
            # of the repeat uses per-step RNG restore instead of saving new RNG states.
            # restore_ppo_snapshot() resets in_replay to False, but for repeats we need it True.
            env.in_replay = True
            env._set_in_replay_next_step = False  # Not needed, we set in_replay directly
            
            # CRITICAL: Update SB3's cached observation to match the restored state.
            # SB3 uses self._last_obs as the first observation for the new rollout.
            # Without this, the policy sees the observation from the END of the previous
            # repeat instead of the START of the cycle, producing different actions.
            obs = env._get_observation()
            self.model._last_obs = np.array([obs])
            # Also sync _last_episode_starts for correct GAE computation
            self.model._last_episode_starts = np.array([True])
            
            # Set forced load hours and shower events for this repeat (so events happen at same time as repeat 0)
            if self.saved_ppo_cycle_events:
                env.set_forced_events_from_cycle(self.saved_ppo_cycle_events)
            
            # Don't increment iteration yet, don't merge metrics yet
            # The iteration will be incremented after all repeats complete
            return
        
        # No repeat needed or max repeats reached
        if self.current_repeat > 0:
            # Reset temperature tracking
            if hasattr(env, 'current_repeat_temperatures'):
                env.current_repeat_temperatures = []
            
            # Print the final repeat's results
            if not cold_event:
                print(f"Iteration {self.iteration:4d}/{self.num_iterations} [SOLVED], repeat {self.current_repeat}", flush=True)
            else:
                # Cold event still present — print using current priority's data
                issue, delay_str, load_hour_str, temp_to_show, day_of_iteration, hour_of_day, shortfall = _category_print_info(self.current_priority)
                
                if issue != 'none':
                    issue_delay_str = f"[{issue}, {delay_str}]"
                    hour_shortfall_str = f"day {day_of_iteration}, hour {hour_of_day:2d}, shortfall {shortfall:4.1f}°C, load_hour {load_hour_str},"
                else:
                    issue_delay_str = "[No cold event]"
                    hour_shortfall_str = "day  -, hour  -, shortfall   - °C, load_hour  -,"
                
                print(f"Iteration {self.iteration:4d}/{self.num_iterations} {issue_delay_str}, {hour_shortfall_str} top temp {temp_to_show:.1f}°C, repeat {self.current_repeat}", flush=True)
            
            # Final repeat completed - restore end-of-repeat-0 state so the next
            # iteration starts exactly as if replays never happened.
            if hasattr(self, '_end_of_repeat0_state') and self._end_of_repeat0_state is not None:
                s = self._end_of_repeat0_state
                env.layer_temps = self._end_of_repeat0_layer_temps.copy()
                env.current_step = s['current_step']
                env.hour_of_day = s['hour_of_day']
                env.day_of_week = s['day_of_week']
                env.day_of_year = s['day_of_year']
                env.year = s['year']
                env.ppo_cycle_day = s['ppo_cycle_day']
                env.ambient_temp = s['ambient_temp']
                env.inlet_water_temp = s['inlet_water_temp']
                env.daily_avg_temp = s['daily_avg_temp']
                env.vacation_mode = s['vacation_mode']
                env.vacation_type = s['vacation_type']
                env.hours_until_return = s['hours_until_return']
                env.vacation_just_started = s['vacation_just_started']
                env.vacation_just_ended = s['vacation_just_ended']
                env._prev_vacation_mode = s['_prev_vacation_mode']
                for pid in range(env.num_people):
                    env.people_state[pid] = dict(s['people_state'][pid])
                    env.people_state[pid]['shower_taken_yesterday'] = s['shower_taken_yesterday'].get(pid, False)
                env.washer_loaded = s['washer_loaded']
                env.washer_running = s['washer_running']
                env.washer_hours_loaded = s['washer_hours_loaded']
                env.washer_time_remaining = s['washer_time_remaining']
                env.washer_scheduled_delay = s['washer_scheduled_delay']
                env.washer_delay_set_this_step = s['washer_delay_set_this_step']
                env.washer_frozen_delay = s['washer_frozen_delay']
                env.washer_cooldown_hours = s['washer_cooldown_hours']
                env.washer_cycle_completed_yesterday = s['washer_cycle_completed_yesterday']
                env.washer_load_price = s['washer_load_price']
                env.washer_load_hour = s['washer_load_hour']
                env.washer_started_before_peak = s['washer_started_before_peak']
                env.washer_loaded_today = s['washer_loaded_today']
                env.dishwasher_loaded = s['dishwasher_loaded']
                env.dishwasher_running = s['dishwasher_running']
                env.dishwasher_hours_loaded = s['dishwasher_hours_loaded']
                env.dishwasher_time_remaining = s['dishwasher_time_remaining']
                env.dishwasher_scheduled_delay = s['dishwasher_scheduled_delay']
                env.dishwasher_delay_set_this_step = s['dishwasher_delay_set_this_step']
                env.dishwasher_frozen_delay = s['dishwasher_frozen_delay']
                env.dishwasher_cooldown_hours = s['dishwasher_cooldown_hours']
                env.dishwasher_cycle_completed_yesterday = s['dishwasher_cycle_completed_yesterday']
                env.dishwasher_load_price = s['dishwasher_load_price']
                env.dishwasher_load_hour = s['dishwasher_load_hour']
                env.dishwasher_started_before_peak = s['dishwasher_started_before_peak']
                env.dishwasher_loaded_today = s['dishwasher_loaded_today']
                env.simultaneous_start_today = s['simultaneous_start_today']
                env.washer_started_today = s['washer_started_today']
                env.dishwasher_started_today = s['dishwasher_started_today']
                env.washer_start_hour_today = s['washer_start_hour_today']
                env.dishwasher_start_hour_today = s['dishwasher_start_hour_today']
                env.prev_washer_loaded = s['prev_washer_loaded']
                env.prev_dishwasher_loaded = s['prev_dishwasher_loaded']
                env.washer_loaded_yesterday = s['washer_loaded_yesterday']
                env.dishwasher_loaded_yesterday = s['dishwasher_loaded_yesterday']
                if 'deferred_showers' in s:
                    from collections import defaultdict
                    env.deferred_showers = defaultdict(list, s['deferred_showers'])
                env.temp_model.current_day = s['temp_model_current_day']
                env.temp_model.daily_avg_temp = s['temp_model_daily_avg_temp']
                env.daily_cost_accumulator = s['daily_cost_accumulator']
                self._end_of_repeat0_state = None
            elif self.ppo_cycle_state is not None:
                env.restore_ppo_snapshot()
            env.in_replay = False
            env.in_repeat_due_to_shower = False  # Reset the shower repeat flag
            self.current_repeat = 0
            self.ppo_cycle_state = None
            
            # Clear forced events for next iteration
            env.clear_forced_events()
            self.saved_ppo_cycle_events = {}
        
        # Reset persistent rollout state after each rollout (regardless of repeats)
        env.cold_event_in_ppo_rollout = False
        env.cold_shower_in_ppo_rollout = False
        env.washer_cold_event_in_ppo_rollout = False
        env.dishwasher_cold_event_in_ppo_rollout = False
        env.cold_shower_temp_shortfall_rollout = 0.0
        
        # Clear event timings for next PPO cycle (only if NOT in a repeat)
        # During repeats, we need to preserve ppo_cycle_event_timings so forced events can be applied
        if self.current_repeat == 0:
            env.ppo_cycle_event_timings = {
                'washer_loads': [],
                'dishwasher_loads': [],
                'shower_events': []
            }
            # Save snapshot and clear temperature tracking NOW, before the next step runs.
            # SB3 runs the first step of the next rollout BEFORE calling reset(),
            # so deferring to reset() would cause that step's temperature to be
            # appended to the old repeat_0_temperatures list and then lost when
            # reset() clears it — resulting in a 191 vs 192 length mismatch.
            env.save_ppo_snapshot()
            env.repeat_0_temperatures = []
            env.current_repeat_temperatures = []
            env.repeat_0_random_states = []
            env._need_snapshot_save = False
        
        # Print iteration line for every PPO cycle (not just reports)
        # Use the current priority's worst cold event data
        issue, delay_str, load_hour_str, temp_to_show, day_of_iteration, hour_of_day, shortfall = _category_print_info(self.current_priority)
        
        if issue != 'none':
            issue_delay_str = f"[{issue}, {delay_str}]"
            hour_shortfall_str = f"day {day_of_iteration}, hour {hour_of_day:2d}, shortfall {shortfall:4.1f}°C, load_hour {load_hour_str},"
        else:
            issue_delay_str = "[No cold event]"
            hour_shortfall_str = "day  -, hour  -, shortfall   - °C, load_hour  -,"
        
        # Only print repeat 0 line if we haven't already printed it at the beginning of repeats
        if not self.repeat_0_line_printed:
            print(f"Iteration {self.iteration:4d}/{self.num_iterations} {issue_delay_str}, {hour_shortfall_str} top temp {temp_to_show:.1f}°C, repeat 0", flush=True)
        
        # Reset flag for next iteration
        self.repeat_0_line_printed = False
        
        # Increment iteration ONLY after all repeats are done (when current_repeat is 0)
        # During repeats, current_repeat > 0, so we don't increment
        if self.current_repeat == 0:
            self.iteration += 1
        self.steps_in_iteration = 0
        
        # Reset category-specific cold event counts for next iteration
        self.washer_cold_event_count = 0
        self.dishwasher_cold_event_count = 0
        self.shower_cold_event_count = 0
        self.max_repeats = self.n_repeats
        self.current_priority = 'none'
        
        # Reset category-specific worst cold event tracking for next rollout
        if hasattr(env, 'worst_washer_cold_type'):
            env.worst_washer_cold_type = 'none'
            env.worst_washer_cold_shortfall = 0.0
            env.worst_washer_cold_temp = 0.0
            env.worst_washer_cold_hour = 0
            env.worst_washer_cold_delay = 0
        
        if hasattr(env, 'worst_dishwasher_cold_type'):
            env.worst_dishwasher_cold_type = 'none'
            env.worst_dishwasher_cold_shortfall = 0.0
            env.worst_dishwasher_cold_temp = 0.0
            env.worst_dishwasher_cold_hour = 0
            env.worst_dishwasher_cold_delay = 0
        
        if hasattr(env, 'worst_shower_cold_type'):
            env.worst_shower_cold_type = 'none'
            env.worst_shower_cold_shortfall = 0.0
            env.worst_shower_cold_temp = 0.0
            env.worst_shower_cold_hour = 0
            env.worst_shower_cold_delay = 0
        
        # Update learning rate
        new_lr = calculate_learning_rate(self.base_lr, self.iteration)
        self.model.learning_rate = new_lr
        
        # Track simultaneous start deltas from env cumulative counters
        sim_delta = env.total_simultaneous_start_days - self._prev_sim_start_days
        both_delta = env.total_both_loaded_days - self._prev_both_loaded_days
        dw_before_w_delta = env.total_dishwasher_before_washer_days - self._prev_dw_before_w_days
        
        # Use repeat 0 metrics if available (from repeats), otherwise use current iter_metrics
        metrics_to_report = self.repeat_0_metrics if self.repeat_0_metrics is not None else self.iter_metrics
        
        metrics_to_report['simultaneous_start_days'] = sim_delta
        metrics_to_report['both_loaded_days'] = both_delta
        metrics_to_report['dishwasher_before_washer_days'] = dw_before_w_delta
        self._prev_sim_start_days = env.total_simultaneous_start_days
        self._prev_both_loaded_days = env.total_both_loaded_days
        self._prev_dw_before_w_days = env.total_dishwasher_before_washer_days
        
        # Merge iteration metrics into short and long accumulators
        self._merge_metrics_into(self.short_metrics, metrics_to_report)
        self.short_metrics_count += 1
        self._merge_metrics_into(self.long_metrics, metrics_to_report)
        self.long_metrics_count += 1
        
        # Determine report type
        is_short_report = (self.iteration % self.short_report_interval == 0)
        is_long_report = (self.iteration % self.long_report_interval == 0)
        
        # Note: Iteration line is already printed in _on_rollout_end, no need to print again here
        
        if is_short_report:
            try:
                derived = self._derive_report_metrics(self.short_metrics)
                self._print_full_report(derived, env.day_of_year, env.ambient_temp,
                    f"SHORT REPORT (avg over {self.short_report_interval} iter)")
                self._write_csv(derived)
            except Exception as e:
                import traceback
                print(f"\n[ERROR] Short report failed at iteration {self.iteration}: {e}")
                traceback.print_exc()
            self._reset_short_accumulators()
        
        if is_long_report:
            try:
                derived = self._derive_report_metrics(self.long_metrics)
                self._print_full_report(derived, env.day_of_year, env.ambient_temp,
                    f"LONG REPORT (avg over {self.long_report_interval} iter)")
            except Exception as e:
                import traceback
                print(f"\n[ERROR] Long report failed at iteration {self.iteration}: {e}")
                traceback.print_exc()
            self._reset_long_accumulators()
        
        # Checkpoint
        if self.checkpoint_interval > 0 and self.iteration % self.checkpoint_interval == 0 and self.iteration > 0:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            checkpoint_path = f"models/checkpoint_{self.num_iterations}iter_{self.iteration}_{timestamp}.zip"
            print(f"\n[CHECKPOINT] Saving model at iteration {self.iteration}: {checkpoint_path}")
            self.model.save(checkpoint_path)
            print(f"[OK] Checkpoint saved\n")
        
        # Reset iteration accumulators for next iteration
        self._reset_iteration_accumulators()

    def _print_full_report(self, metrics, day_of_year, ambient_temp, report_label):
        """Print a full progress report."""
        print(f"\n{'='*120}")
        print(f"{report_label} - ITERATION {self.iteration}/{self.num_iterations}")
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
        print(f"  Washer Late Start %:            {metrics['washer_late_percentage']:8.1f}%")
        print(f"  Dishwasher Late Start %:        {metrics['dishwasher_late_percentage']:8.1f}%")
        print()
        print(f"VACATION PREHEATING (Smart Only):")
        print(f"  Vacation Occurrences:           {metrics['vacation_occurrences']:8.0f}")
        avg_start = np.mean(metrics['tank_temps_at_vacation_start_hour']) if metrics['tank_temps_at_vacation_start_hour'] else 0
        avg_preheating_start = np.mean(metrics['tank_temps_preheating_start']) if metrics['tank_temps_preheating_start'] else 0
        avg_preheating_end = np.mean(metrics['tank_temps_preheating_end']) if metrics['tank_temps_preheating_end'] else 0
        temp_increase = avg_preheating_end - avg_preheating_start
        avg_heating_preheat = np.mean(metrics['heating_levels_preheating']) if metrics['heating_levels_preheating'] else 0
        avg_heating_rest = np.mean(metrics['heating_levels_rest_of_vacation']) if metrics['heating_levels_rest_of_vacation'] else 0
        print(f"  Avg Top Temp at Vacation Start: {avg_start:8.1f}°C")
        print(f"  Avg Top Temp (Preheating Start): {avg_preheating_start:8.1f}°C")
        print(f"  Avg Top Temp (Preheating End):   {avg_preheating_end:8.1f}°C")
        print(f"  Temperature Increase (Preheating): {temp_increase:8.1f}°C")
        print(f"  Avg Heating Level (Rest):       {avg_heating_rest:8.2f} (0-4 scale)")
        print(f"  Avg Heating Level (Preheating): {avg_heating_preheat:8.2f} (0-4 scale)")
        print()
        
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

    def _write_csv(self, metrics):
        """Write metrics to CSV file."""
        try:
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
                'washer_late_percentage': metrics['washer_late_percentage'],
                'dishwasher_late_percentage': metrics['dishwasher_late_percentage'],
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
                'vacation_occurrences': metrics['vacation_occurrences'],
                'avg_tank_temp_7h_before_return': np.mean(metrics['tank_temps_7h_before_return']) if metrics['tank_temps_7h_before_return'] else 0,
                'avg_tank_temp_at_return': np.mean(metrics['tank_temps_at_return']) if metrics['tank_temps_at_return'] else 0,
                'avg_tank_temp_at_vacation_start': np.mean(metrics['tank_temps_at_vacation_start_hour']) if metrics['tank_temps_at_vacation_start_hour'] else 0,
                'avg_heating_preheating': np.mean(metrics['heating_levels_preheating']) if metrics['heating_levels_preheating'] else 0,
                'avg_heating_rest_of_vacation': np.mean(metrics['heating_levels_rest_of_vacation']) if metrics['heating_levels_rest_of_vacation'] else 0,
                'ns_avg_electrical_cost_per_day': metrics['ns_avg_electrical_cost_per_day'],
                'ns_avg_total_daily_cost_all_days': metrics['ns_avg_total_daily_cost_all_days'],
                'ns_offpeak_cost_percentage': metrics['ns_offpeak_cost_percentage'],
                'ns_peak_cost_percentage': metrics['ns_peak_cost_percentage'],
                'ns_heating_0_pct': metrics['ns_heating_distribution'][0],
                'ns_heating_1_pct': metrics['ns_heating_distribution'][1],
                'ns_heating_2_pct': metrics['ns_heating_distribution'][2],
                'ns_heating_3_pct': metrics['ns_heating_distribution'][3],
                'ns_heating_4_pct': metrics['ns_heating_distribution'][4],
                'ns_avg_top_temperature': metrics['ns_avg_top_temperature'],
                'ns_avg_bottom_temperature': metrics['ns_avg_bottom_temperature'],
                'ns_avg_tank_temperature_non_vacation': metrics['ns_avg_tank_temperature_non_vacation'],
                'ns_min_tank_temperature_vacation': metrics['ns_min_tank_temperature_vacation'],
                'ns_cold_shower_percentage': metrics['ns_cold_shower_percentage'],
                'ns_avg_shower_cold_temp_difference': metrics['ns_avg_shower_cold_temp_difference'],
                'ns_total_showers': metrics['ns_total_showers'],
                'ns_total_cold_showers': metrics['ns_total_cold_showers'],
                'ns_washer_cold_start_percentage': metrics['ns_washer_cold_start_percentage'],
                'ns_avg_washer_water_temp': metrics['ns_avg_washer_water_temp'],
                'ns_avg_washer_cold_temp_difference': metrics['ns_avg_washer_cold_temp_difference'],
                'ns_washer_optimal_timing_percentage': metrics['ns_washer_optimal_timing_percentage'],
                'ns_washer_peak_percentage': metrics['ns_washer_peak_percentage'],
                'ns_total_washer_starts': metrics['ns_total_washer_starts'],
                'ns_dishwasher_cold_start_percentage': metrics['ns_dishwasher_cold_start_percentage'],
                'ns_avg_dishwasher_water_temp': metrics['ns_avg_dishwasher_water_temp'],
                'ns_avg_dishwasher_cold_temp_difference': metrics['ns_avg_dishwasher_cold_temp_difference'],
                'ns_dishwasher_optimal_timing_percentage': metrics['ns_dishwasher_optimal_timing_percentage'],
                'ns_dishwasher_peak_percentage': metrics['ns_dishwasher_peak_percentage'],
                'ns_total_dishwasher_starts': metrics['ns_total_dishwasher_starts'],
                'daily_cost_savings': metrics['ns_avg_total_daily_cost_all_days'] - metrics['avg_total_daily_cost_all_days'],
                'daily_cost_savings_pct': ((metrics['ns_avg_total_daily_cost_all_days'] - metrics['avg_total_daily_cost_all_days']) / metrics['ns_avg_total_daily_cost_all_days'] * 100) if metrics['ns_avg_total_daily_cost_all_days'] > 0 else 0,
                'projected_annual_savings': (metrics['ns_avg_total_daily_cost_all_days'] - metrics['avg_total_daily_cost_all_days']) * 365,
            }

            # Add histogram data
            for hour in range(24):
                csv_row[f'shower_person0_hour{hour:02d}'] = metrics['shower_person0_histogram'][hour]
                csv_row[f'shower_person1_hour{hour:02d}'] = metrics['shower_person1_histogram'][hour]
                csv_row[f'shower_person2_hour{hour:02d}'] = metrics['shower_person2_histogram'][hour]
                csv_row[f'shower_person3_hour{hour:02d}'] = metrics['shower_person3_histogram'][hour]
                csv_row[f'washer_load_transition_hour{hour:02d}'] = metrics['washer_load_transition_histogram'][hour]
                csv_row[f'washer_start_hour{hour:02d}'] = metrics['washer_start_histogram'][hour]
                csv_row[f'dishwasher_load_transition_hour{hour:02d}'] = metrics['dishwasher_load_transition_histogram'][hour]
                csv_row[f'dishwasher_start_hour{hour:02d}'] = metrics['dishwasher_start_histogram'][hour]
                csv_row[f'top_temp_hour{hour:02d}'] = metrics['top_temp_histogram'][hour]
                csv_row[f'heating_action_hour{hour:02d}'] = metrics['heating_action_histogram'][hour]

            self.csv_writer.writerow(csv_row)
            self.csv_file.flush()
        except Exception as e:
            import traceback
            print(f"\n[ERROR] CSV write failed at iteration {self.iteration}: {e}")
            traceback.print_exc()
            print(f"[ERROR] Problematic metrics keys: {list(metrics.keys())}")
            # Don't re-raise - allow training to continue despite CSV failure


    def _on_training_end(self) -> None:
        """Called at the end of training."""
        print("\n" + "="*120)
        print("TRAINING COMPLETE")
        print("="*120)
        if self.csv_file:
            self.csv_file.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train smart home model with delay-based control')
    parser.add_argument('pretrained_model_path', type=str, help='Path to pretrained model (use "None" for scratch)')
    parser.add_argument('learning_rate', type=float, help='Learning rate for PPO (e.g., 0.0003)')
    parser.add_argument('thr_normal', type=float, help='Non-smart normal operation threshold (deg C)')
    parser.add_argument('thr_vacation', type=float, help='Non-smart vacation mode threshold (deg C)')
    parser.add_argument('num_iterations', type=int, help='Number of iterations to train')
    parser.add_argument('short_report', type=int, help='Short report interval (iterations)')
    parser.add_argument('long_report', type=int, help='Long report interval (iterations)')
    parser.add_argument('--n_repeats', type=int, default=0, help='Number of PPO cycle repeats for cold events (0=disabled)')
    args = parser.parse_args()
    
    pretrained_model_path = args.pretrained_model_path
    learning_rate = args.learning_rate
    thr_normal = args.thr_normal
    thr_vacation = args.thr_vacation
    num_iterations = args.num_iterations
    short_report = args.short_report
    long_report = args.long_report
    n_repeats = args.n_repeats
    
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
    print(f"PPO Cycle Repeats: {n_repeats}")
    print("="*120)
    print()
    
    if pretrained_model_path and not os.path.exists(pretrained_model_path):
        print(f"ERROR: Pretrained model not found at {pretrained_model_path}")
        sys.exit(1)
    
    print("Creating training environment...")
    # Enable replay mode when n_repeats > 0
    replay_mode = (n_repeats > 0)
    base_env = SmartHomeWaterHeaterEnv(config={'replay_mode': replay_mode, 'replay_n_repeats': n_repeats})
    
    if pretrained_model_path:
        print("Loading pretrained PPO model...")
        # First load just to get the parameters
        loaded_model = PPO.load(pretrained_model_path, env=base_env, device='cpu')
        
        # Create a new model with the correct n_steps
        print("Creating new model with correct n_steps=192...")
        policy_kwargs = dict(
            net_arch=[dict(pi=[512, 256, 128, 64, 32], vf=[512, 256, 128, 64, 32])]
        )
        model = PPO(
            MlpPolicy,
            base_env,
            policy_kwargs=policy_kwargs,
            learning_rate=learning_rate,
            n_steps=192,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            verbose=0,
            device='cpu'
        )
        
        # Load the weights from the pretrained model
        model.set_parameters(pretrained_model_path)
        
        # Suppress SB3 verbose logger output
        model.verbose = 0
        model.set_logger(configure(folder=None, format_strings=[]))
    else:
        print("Creating new PPO model with enhanced architecture...")
        policy_kwargs = dict(
            net_arch=[dict(pi=[512, 256, 128, 64, 32], vf=[512, 256, 128, 64, 32])]
        )
        model = PPO(
            MlpPolicy,
            base_env,
            policy_kwargs=policy_kwargs,
            learning_rate=learning_rate,
            n_steps=192,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            verbose=0,
            device='cpu'
        )
        model.set_logger(configure(folder=None, format_strings=[]))
    
    callback = ProgressReportCallback(
        num_iterations=num_iterations,
        short_report_interval=short_report,
        long_report_interval=long_report,
        steps_per_iteration=192,
        checkpoint_interval=1000,
        thr_normal=thr_normal,
        thr_vacation=thr_vacation,
        base_lr=learning_rate,
        n_repeats=n_repeats,
        verbose=0
    )
    
    print(f"Starting training for {num_iterations} iterations...")
    print(f"Short report every {short_report} iter, Long report every {long_report} iter")
    # Use a large total_timesteps value and let the callback stop training when iteration >= num_iterations
    # We can't predict how many repeats will happen, so we use a large buffer
    total_timesteps = 10000000  # 10M timesteps to ensure we don't run out
    print(f"Training until {num_iterations} iterations are completed (callback will stop training)")
    print(f"Total timesteps budget: {total_timesteps}")
    print()
    model.learn(total_timesteps=total_timesteps, callback=callback)
    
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
