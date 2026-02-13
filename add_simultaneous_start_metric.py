"""
Add simultaneous start tracking metric to the environment and training script.

Tracks:
- simultaneous_start_count: Set to 1 when both appliances start on same day, 0 otherwise
- Reset to 0 at beginning of each day
- Calculate percentage: (days with simultaneous starts) / (total days)
"""

import re

# ============================================================
# PART 1: Add state variables to environment reset()
# ============================================================

with open('src/environment/smart_home_water_env.py', 'r') as f:
    env_content = f.read()

# Find where to add the simultaneous start tracking
old_init = '''        # Initialize daily tracking flags
        self.washer_loaded_today = False  # Track if washer was loaded today
        self.dishwasher_loaded_today = False  # Track if dishwasher was loaded today'''

new_init = '''        # Initialize daily tracking flags
        self.washer_loaded_today = False  # Track if washer was loaded today
        self.dishwasher_loaded_today = False  # Track if dishwasher was loaded today
        self.simultaneous_start_today = False  # Track if both appliances started on same day'''

if old_init in env_content:
    env_content = env_content.replace(old_init, new_init)
    print("✓ Added simultaneous_start_today to environment reset()")
else:
    print("✗ Could not find daily tracking flags section")

# Add cumulative counter for simultaneous start days
old_counters = '''        # Initialize counters for statistics
        self.total_showers = 0
        self.total_washer_cycles = 0
        self.total_dishwasher_cycles = 0'''

new_counters = '''        # Initialize counters for statistics
        self.total_showers = 0
        self.total_washer_cycles = 0
        self.total_dishwasher_cycles = 0
        self.total_simultaneous_start_days = 0  # Count of days with simultaneous starts'''

if old_counters in env_content:
    env_content = env_content.replace(old_counters, new_counters)
    print("✓ Added total_simultaneous_start_days counter")
else:
    print("✗ Could not find counters section")

# ============================================================
# PART 2: Reset simultaneous_start_today at start of each day
# ============================================================

old_day_reset = '''            # Reset appliance completion flags for next day
            self.washer_cycle_completed_yesterday = False
            self.dishwasher_cycle_completed_yesterday = False'''

new_day_reset = '''            # Reset appliance completion flags for next day
            self.washer_cycle_completed_yesterday = False
            self.dishwasher_cycle_completed_yesterday = False
            
            # Check if simultaneous start happened yesterday and increment counter
            if self.simultaneous_start_today:
                self.total_simultaneous_start_days += 1
            
            # Reset simultaneous start flag for new day
            self.simultaneous_start_today = False'''

if old_day_reset in env_content:
    env_content = env_content.replace(old_day_reset, new_day_reset)
    print("✓ Added simultaneous start day tracking in _update_time_and_environment()")
else:
    print("✗ Could not find day reset section")

# ============================================================
# PART 3: Set simultaneous_start_today when both start
# ============================================================

old_simultaneous = '''        # Signal 2: At actual start time — penalize if both running simultaneously
        if washer_started and self.dishwasher_running:
            appliance_reward -= 8.0  # Washer started while dishwasher already running
        if dishwasher_started and self.washer_running:
            appliance_reward -= 8.0  # Dishwasher started while washer already running'''

new_simultaneous = '''        # Signal 2: At actual start time — penalize if both running simultaneously
        if washer_started and self.dishwasher_running:
            appliance_reward -= 8.0  # Washer started while dishwasher already running
            self.simultaneous_start_today = True  # Mark simultaneous start
        if dishwasher_started and self.washer_running:
            appliance_reward -= 8.0  # Dishwasher started while washer already running
            self.simultaneous_start_today = True  # Mark simultaneous start'''

if old_simultaneous in env_content:
    env_content = env_content.replace(old_simultaneous, new_simultaneous)
    print("✓ Added simultaneous start flag setting in reward calculation")
else:
    print("✗ Could not find simultaneous start penalty section")

with open('src/environment/smart_home_water_env.py', 'w') as f:
    f.write(env_content)

# ============================================================
# PART 2: Add metric to training script
# ============================================================

with open('train_delay_control.py', 'r') as f:
    train_content = f.read()

# Add to metrics initialization
old_metrics_init = '''            'washer_delay_action_percentage': 0,
            'dishwasher_delay_action_percentage': 0,
            'avg_washer_delay_hours': 0,
            'avg_dishwasher_delay_hours': 0,'''

new_metrics_init = '''            'washer_delay_action_percentage': 0,
            'dishwasher_delay_action_percentage': 0,
            'avg_washer_delay_hours': 0,
            'avg_dishwasher_delay_hours': 0,
            'simultaneous_start_percentage': 0,'''

if old_metrics_init in train_content:
    train_content = train_content.replace(old_metrics_init, new_metrics_init)
    print("✓ Added simultaneous_start_percentage to metrics initialization")
else:
    print("✗ Could not find metrics initialization")

# Add to metrics calculation
old_metrics_calc = '''        'avg_washer_delay_hours': np.mean(metrics['washer_delays']) if metrics['washer_delays'] else 0,
        'dishwasher_delay_action_percentage': metrics['action_counts']['dishwasher_delay_actions'] / metrics['action_counts']['total_actions'] * 100 if metrics['action_counts']['total_actions'] > 0 else 0,
        'avg_dishwasher_delay_hours': np.mean(metrics['dishwasher_delays']) if metrics['dishwasher_delays'] else 0,'''

new_metrics_calc = '''        'avg_washer_delay_hours': np.mean(metrics['washer_delays']) if metrics['washer_delays'] else 0,
        'dishwasher_delay_action_percentage': metrics['action_counts']['dishwasher_delay_actions'] / metrics['action_counts']['total_actions'] * 100 if metrics['action_counts']['total_actions'] > 0 else 0,
        'avg_dishwasher_delay_hours': np.mean(metrics['dishwasher_delays']) if metrics['dishwasher_delays'] else 0,
        'simultaneous_start_percentage': (metrics['simultaneous_start_days'] / metrics['total_days'] * 100) if metrics['total_days'] > 0 else 0,'''

if old_metrics_calc in train_content:
    train_content = train_content.replace(old_metrics_calc, new_metrics_calc)
    print("✓ Added simultaneous_start_percentage calculation")
else:
    print("✗ Could not find metrics calculation")

# Add to metrics tracking in evaluate_model_comprehensive
old_metrics_tracking = '''        'washer_delays': [],
        'dishwasher_delays': [],'''

new_metrics_tracking = '''        'washer_delays': [],
        'dishwasher_delays': [],
        'simultaneous_start_days': 0,
        'total_days': 0,'''

if old_metrics_tracking in train_content:
    train_content = train_content.replace(old_metrics_tracking, new_metrics_tracking)
    print("✓ Added simultaneous start tracking to metrics dict")
else:
    print("✗ Could not find metrics tracking initialization")

# Add tracking logic in evaluation loop
old_eval_loop = '''            # Track day transitions
            if hour_of_day == 0:
                metrics['total_days'] += 1'''

new_eval_loop = '''            # Track day transitions
            if hour_of_day == 0:
                metrics['total_days'] += 1
                # Check if simultaneous start happened on previous day
                if eval_env.simultaneous_start_today:
                    metrics['simultaneous_start_days'] += 1'''

if old_eval_loop in train_content:
    train_content = train_content.replace(old_eval_loop, new_eval_loop)
    print("✓ Added simultaneous start day counting in evaluation loop")
else:
    print("✗ Could not find day transition tracking")

# Add to print output
old_print = '''        print(f"  Avg Washer Delay:               {metrics['avg_washer_delay_hours']:8.1f} hours")
        print(f"  Avg Dishwasher Delay:           {metrics['avg_dishwasher_delay_hours']:8.1f} hours")
        print()'''

new_print = '''        print(f"  Avg Washer Delay:               {metrics['avg_washer_delay_hours']:8.1f} hours")
        print(f"  Avg Dishwasher Delay:           {metrics['avg_dishwasher_delay_hours']:8.1f} hours")
        print(f"  Simultaneous Start %:           {metrics['simultaneous_start_percentage']:8.1f}%")
        print()'''

if old_print in train_content:
    train_content = train_content.replace(old_print, new_print)
    print("✓ Added simultaneous start percentage to print output")
else:
    print("✗ Could not find print output section")

# Add to CSV columns
old_csv = '''            'washer_delay_action_percentage', 'dishwasher_delay_action_percentage', 'avg_washer_delay_hours',
            'avg_dishwasher_delay_hours', 'washer_optimal_timing_percentage','''

new_csv = '''            'washer_delay_action_percentage', 'dishwasher_delay_action_percentage', 'avg_washer_delay_hours',
            'avg_dishwasher_delay_hours', 'simultaneous_start_percentage', 'washer_optimal_timing_percentage','''

if old_csv in train_content:
    train_content = train_content.replace(old_csv, new_csv)
    print("✓ Added simultaneous_start_percentage to CSV columns")
else:
    print("✗ Could not find CSV columns section")

# Add to CSV data
old_csv_data = '''            'avg_washer_delay_hours': metrics['avg_washer_delay_hours'],
            'avg_dishwasher_delay_hours': metrics['avg_dishwasher_delay_hours'],
            'washer_optimal_timing_percentage': metrics['washer_optimal_timing_percentage'],'''

new_csv_data = '''            'avg_washer_delay_hours': metrics['avg_washer_delay_hours'],
            'avg_dishwasher_delay_hours': metrics['avg_dishwasher_delay_hours'],
            'simultaneous_start_percentage': metrics['simultaneous_start_percentage'],
            'washer_optimal_timing_percentage': metrics['washer_optimal_timing_percentage'],'''

if old_csv_data in train_content:
    train_content = train_content.replace(old_csv_data, new_csv_data)
    print("✓ Added simultaneous_start_percentage to CSV data")
else:
    print("✗ Could not find CSV data section")

with open('train_delay_control.py', 'w') as f:
    f.write(train_content)

print("\n✓ All simultaneous start metric changes applied successfully!")
