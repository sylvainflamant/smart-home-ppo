import gymnasium as gym
import numpy as np
from gymnasium import spaces
from typing import Dict, Any, Tuple, Optional, List
from collections import defaultdict
import math
import random


class SanJoseTemperatureModel:
    """
    Temperature modeling for San Jose, California
    
    Features:
    - Daily average temperature based on monthly averages
    - Hourly diurnal variation (±7°C around daily average)
    - Underground inlet water temperature (4-30°C)
    - Multiple noise layers for realism
    """
    
    def __init__(self):
        self.daily_avg_temp = None
        self.current_day = None
        
        # San Jose monthly average temperatures (°C)
        self.monthly_temps = {
            1: 10.0,   # January
            2: 11.5,   # February
            3: 13.0,   # March
            4: 14.5,   # April
            5: 17.0,   # May
            6: 19.5,   # June
            7: 21.0,   # July
            8: 21.5,   # August
            9: 20.5,   # September
            10: 17.5,  # October
            11: 13.5,  # November
            12: 10.5   # December
        }
        
        self.annual_avg = 15.5  # °C
    
    def get_daily_average(self, day_of_year):
        """
        Calculate daily average temperature with weather variation
        Uses linear interpolation between monthly averages for smooth transitions
        Month boundaries are shifted by half a month so Jan 1 is midway between Dec and Jan
        
        Args:
            day_of_year: Day of year (1-365)
            
        Returns:
            Daily average temperature (°C)
        """
        # Calculate day within year (0-364)
        day_in_year = day_of_year - 1
        
        # Calculate which month and position within month
        # Each month is approximately 30.42 days (365/12)
        # Shift by half month (15.21 days) so Jan 1 is at midpoint between Dec and Jan
        days_per_month = 365.0 / 12.0
        month_float = (day_in_year + days_per_month / 2.0) / days_per_month  # 0.5-12.5
        
        # Get current and next month (with wraparound for December->January)
        current_month = int(month_float) % 12
        if current_month == 0:
            current_month = 12
        next_month = (current_month % 12) + 1
        
        # Interpolation factor (0-1) within the month
        interpolation_factor = month_float - int(month_float)
        
        # Get temperatures for current and next month
        current_temp = self.monthly_temps[current_month]
        next_temp = self.monthly_temps[next_month]
        
        # Linear interpolation between months
        base_temp = current_temp + (next_temp - current_temp) * interpolation_factor
        
        # Day-to-day weather variation (±2°C standard deviation)
        daily_noise = random.gauss(0, 2.0)
        
        daily_avg = base_temp + daily_noise
        
        # Clamp to valid range
        return max(0, min(45, daily_avg))
    
    def get_hourly_temp(self, hour_of_day, daily_avg):
        """
        Calculate hourly ambient temperature with diurnal variation
        
        Args:
            hour_of_day: Hour of day (0-23)
            daily_avg: Daily average temperature (°C)
            
        Returns:
            Hourly ambient temperature (°C)
        """
        # Sinusoidal diurnal pattern
        # Minimum at hour 5 (5 AM), maximum at hour 15 (3 PM)
        hour_offset = hour_of_day - 5
        
        # Amplitude: 7°C (gives -7 to +7°C range)
        diurnal_variation = 7.0 * math.sin((hour_offset - 5) * math.pi / 12.0)
        
        # Hourly weather noise (±1.5°C standard deviation)
        hourly_noise = random.gauss(0, 1.5)
        
        # Final temperature
        ambient_temp = daily_avg + diurnal_variation + hourly_noise
        
        # Clamp to valid range
        return max(0, min(45, ambient_temp))
    
    def get_inlet_temp(self, daily_avg):
        """
        Calculate underground water temperature
        
        Underground water characteristics:
        - More stable than air temperature
        - Lags seasonal changes
        - Warmer in winter, cooler in summer (relative to air)
        
        Args:
            daily_avg: Daily average air temperature (°C)
            
        Returns:
            Underground water temperature (°C)
        """
        # Weighted average: 70% daily, 30% annual
        # This creates damped response to air temperature
        base_inlet_temp = 0.7 * daily_avg + 0.3 * self.annual_avg
        
        # Small variation for soil conditions (±1°C)
        inlet_noise = random.gauss(0, 1.0)
        
        inlet_temp = base_inlet_temp + inlet_noise
        
        # Clamp to valid range
        # Min 4°C: Ground doesn't freeze in San Jose
        # Max 30°C: Ground stays cooler than hot summer air
        return max(4, min(30, inlet_temp))
    
    def update(self, day_of_year, hour_of_day):
        """
        Update all temperatures for current time
        
        Args:
            day_of_year: Day of year (1-365)
            hour_of_day: Hour of day (0-23)
            
        Returns:
            dict with ambient_temp, inlet_water_temp, daily_avg_temp
        """
        # Update daily average if day changed
        if self.current_day != day_of_year:
            self.current_day = day_of_year
            self.daily_avg_temp = self.get_daily_average(day_of_year)
        
        # Calculate current temperatures
        ambient_temp = self.get_hourly_temp(hour_of_day, self.daily_avg_temp)
        inlet_temp = self.get_inlet_temp(self.daily_avg_temp)
        
        return {
            'ambient_temp': ambient_temp,
            'inlet_water_temp': inlet_temp,
            'daily_avg_temp': self.daily_avg_temp
        }


class SmartHomeWaterHeaterEnv(gym.Env):
    """
    Advanced Smart Home Water Heater Environment for Reinforcement Learning
    
    Features:
    - 4 household members with individual preferences and schedules
    - Washer and dishwasher appliances with optimal temperature requirements
    - Vacation mode with pre-return heating
    - Stratified tank model with realistic thermal dynamics
    - 35+ input observations and multi-action output space
    - Complex reward function balancing cost, comfort, and efficiency
    - Holiday support: Labor Day, Presidents Day, Thanksgiving vacation
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__()
        
        # Configuration
        self.config = config or {}
        self._setup_physical_parameters()
        self._setup_household_members()
        self._setup_appliances()
        self._setup_spaces()
        self._generate_electricity_prices()
        
        # Initialize San Jose temperature model
        self.temp_model = SanJoseTemperatureModel()
        
        # Vacation system - list-based approach
        # Each vacation is (start_day, duration_days, vacation_type)
        # Generated at first reset for each year
        self.vacations = []  # Will be populated in _generate_vacations()
        self.vacation_mode = False
        self.hours_until_return = 0
        self.vacation_type = None
        self.vacation_just_started = False
        self.vacation_just_ended = False
        self._prev_vacation_mode = False
        
        # Day-Replay Algorithm (only active when training from pretrained model)
        self.replay_mode = self.config.get('replay_mode', False)
        self.replay_n_repeats = self.config.get('replay_n_repeats', 0)  # 0 = disabled, N = always replay N times on cold event days
        
        # Flag to track if we're in repeat mode due to shower cold event (set by callback)
        self.in_repeat_due_to_shower = False
        
        # Flag to track if this is the first reset (for continuous time)
        self._first_reset = True
        
        # Temperature tracking for repeat verification
        self.repeat_0_temperatures = []  # List of (ambient_temp, inlet_water_temp) tuples from repeat 0
        self.current_repeat_temperatures = []  # List of (ambient_temp, inlet_water_temp) tuples for current repeat
        self.repeat_0_temp_index = 0  # Index for comparing temperatures
        
        # Random state tracking for deterministic repeats
        self.repeat_0_random_states = []  # List of random states at start of each step during repeat 0
        self.current_step_index = 0  # Current step index for tracking random states
        
        # State variables
        self.reset()
        
    def _setup_physical_parameters(self):
        """Setup physical parameters of the water heating system"""
        # Tank parameters
        self.tank_capacity = self.config.get('tank_capacity', 200)  # liters
        self.tank_layers = 10  # Stratified layers
        self.layer_volume = self.tank_capacity / self.tank_layers  # liters per layer
        
        # Temperature parameters (updated for realistic ranges)
        self.max_temp = self.config.get('max_temp', 90.0)  # °C (updated from 60 to allow higher stratification)
        self.min_safe_temp = self.config.get('min_safe_temp', 2.0)  # °C (updated from 10)
        # inlet_temp is now dynamic from temperature model (4-30°C range)
        
        # Heating parameters (updated to 5000W)
        self.heating_power_max = self.config.get('heating_power', 5000)  # Watts (updated from 4000)
        self.heating_efficiency = self.config.get('heating_efficiency', 0.95)
        
        # Thermal parameters
        self.heat_loss_coeff = self.config.get('heat_loss_coeff', 0.8)  # W/°C
        self.thermal_conductivity = self.config.get('thermal_conductivity', 0.6)  # W/m°C
        self.c_water = 4186  # J/kg°C (specific heat of water)
        self.water_density = 1000  # kg/m³
        
        # Time parameters
        self.dt = 0.1  # 6 minutes (0.1 hours) per substep for thermal dynamics
        self.substeps = 10  # 10 substeps per hour for accurate thermal simulation
        self.max_steps = self.config.get('max_steps', 192)  # 8 days
        
    def _setup_household_members(self):
        """Setup household member profiles and preferences"""
        self.num_people = 4
        
        # Individual profiles
        self.people_profiles = {
            0: {  # Person 1 - Morning person, cooler showers, short
                'name': 'Person1',
                'base_shower_temp': 39.0,  # Updated from 38.0
                'morning_prob': 0.8,
                'evening_prob': 0.2,
                'shower_duration': 8,  # minutes
                'shower_flow_rate': 8,  # liters/minute
                'water_usage_range': (20, 40),  # liters (short shower)
            },
            1: {  # Person 2 - Evening person, hot showers, long
                'name': 'Person2', 
                'base_shower_temp': 42.0,  # Updated from 41.0
                'morning_prob': 0.3,
                'evening_prob': 0.7,
                'shower_duration': 12,
                'shower_flow_rate': 10,
                'water_usage_range': (50, 80),  # liters (long shower)
            },
            2: {  # Person 3 - Flexible, moderate temperature and duration
                'name': 'Person3',
                'base_shower_temp': 40.0,  # Updated from 39.5
                'morning_prob': 0.6,
                'evening_prob': 0.4,
                'shower_duration': 10,
                'shower_flow_rate': 9,
                'water_usage_range': (35, 60),  # liters (medium shower)
            },
            3: {  # Person 4 - Balanced, moderate-hot, medium duration
                'name': 'Person4',
                'base_shower_temp': 41.0,  # Updated from 40.0
                'morning_prob': 0.5,
                'evening_prob': 0.5,
                'shower_duration': 9,
                'shower_flow_rate': 8.5,
                'water_usage_range': (30, 55),  # liters (medium shower)
            }
        }
        
    def _setup_appliances(self):
        """Setup appliance parameters and requirements"""
        self.appliances = {
            'washer': {
                'optimal_temp': 54.0,  # °C (updated from 60)
                'min_temp': 45.0,      # °C
                'water_usage': 70,     # liters per cycle (updated from 80)
                'cycle_duration': 1,   # hours (updated from 2)
            },
            'dishwasher': {
                'optimal_temp': 49.0,  # °C (updated from 65)
                'min_temp': 45.0,      # °C (updated from 50)
                'water_usage': 16,     # liters per cycle (updated from 35)
                'cycle_duration': 1,   # hours (updated from 1.5)
            }
        }
        
    def _setup_spaces(self):
        """Setup observation and action spaces"""
        # Observation space: 34 inputs (3+3+5+16+6+1)
        obs_low = np.array([
            # Tank temperatures (3)
            -100.0, -100.0, -100.0,  # No lower limit - allow unlimited cooling
            
            # Environmental conditions (3) - added season
            0.0, 4.0, 0.0,  # ambient_temp (0-45°C), inlet_water_temp (4-30°C), season (0-3)
            
            # Time and scheduling (5)
            0.0, 0.0, 1.0, 0.24, 0.0,  # hour, day_week, day_year, elec_price (updated from 0.05), vacation_mode
            
            # Household members (16 - 4 per person)
            0.0, 0.0, 35.0, 0.0,  # person_1: home, shower_prob, desired_temp, last_shower
            0.0, 0.0, 35.0, 0.0,  # person_2
            0.0, 0.0, 35.0, 0.0,  # person_3  
            0.0, 0.0, 35.0, 0.0,  # person_4
            
            # Appliances (6) - removed deadline risk indicators
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,  # washer_loaded, hours_loaded, dishwasher_loaded, hours_loaded, washer_running, dishwasher_running
            
            # Previous day activity history (6) - NEW
            0.0, 0.0, 0.0, 0.0,  # person_1-4_showered_yesterday
            0.0, 0.0,             # washer_loaded_yesterday, dishwasher_loaded_yesterday
            
            # Vacation and Return Planning (1)
            0.0,  # hours_until_return
        ], dtype=np.float32)
        
        obs_high = np.array([
            # Tank temperatures (3)
            200.0, 200.0, 200.0,  # No upper limit - allow unlimited heating
            
            # Environmental conditions (3)
            45.0, 30.0, 3.0,  # ambient_temp (0-45°C), inlet_water_temp (4-30°C), season (0-3)
            
            # Time and scheduling (5)
            23.0, 6.0, 365.0, 0.40, 1.0,  # elec_price updated to 0.40 (peak rate)
            
            # Household members (16)
            1.0, 1.0, 46.0, 72.0,  # person_1 (updated from 45.0 to accommodate new base temps)
            1.0, 1.0, 46.0, 72.0,  # person_2
            1.0, 1.0, 46.0, 72.0,  # person_3
            1.0, 1.0, 46.0, 72.0,  # person_4
            
            # Appliances (6)
            1.0, 18.0, 1.0, 18.0, 1.0, 1.0,  # Updated hours_loaded max to 18
            
            # Previous day activity history (6) - NEW
            1.0, 1.0, 1.0, 1.0,  # person_1-4_showered_yesterday
            1.0, 1.0,             # washer_loaded_yesterday, dishwasher_loaded_yesterday
            
            # Vacation and Return Planning (1)
            168.0,  # hours_until_return (max 1 week)
        ], dtype=np.float32)
        
        self.observation_space = spaces.Box(low=obs_low, high=obs_high, dtype=np.float32)
        
        # Action space: Multi-discrete
        # [heating_level (0-4), washer_delay (0-7), dishwasher_delay (0-7)]
        # heating_level: 0=off, 1=1250W, 2=2500W, 3=3750W, 4=5000W
        # washer_delay: 0-7 (0 = immediate start, 1-7 = delay 1-7 hours)
        # dishwasher_delay: 0-7 (0 = immediate start, 1-7 = delay 1-7 hours)
        self.action_space = spaces.MultiDiscrete([5, 8, 8])
        
    def _generate_electricity_prices(self):
        """Generate realistic time-of-use electricity pricing"""
        # Updated pricing structure:
        # Peak: 16:00-21:00 (4 PM - 9 PM) = $0.40/kWh
        # Off-peak: All other hours = $0.24/kWh
        
        self.electricity_prices = np.ones(24) * 0.24  # Off-peak base price
        
        # Peak pricing (evening rush: 16:00-20:59)
        for hour in range(16, 21):
            self.electricity_prices[hour] = 0.40
    
    def _get_day_of_week_for_date(self, year: int, month: int, day: int) -> int:
        """
        Calculate day of week for a given date (0=Monday, 6=Sunday)
        Using Zeller's congruence algorithm
        """
        if month < 3:
            month += 12
            year -= 1
        
        q = day
        m = month
        k = year % 100
        j = year // 100
        
        h = (q + ((13 * (m + 1)) // 5) + k + (k // 4) + (j // 4) - (2 * j)) % 7
        
        # Convert to Monday=0 format (Zeller gives Saturday=0)
        day_of_week = (h + 5) % 7
        return day_of_week
    
    def _is_labor_day(self, month: int, day: int, day_of_week: int) -> bool:
        """
        Check if date is Labor Day (first Monday in September)
        """
        if month != 9:
            return False
        
        # First Monday in September
        if day_of_week == 0 and 1 <= day <= 7:
            return True
        
        return False
    
    def _is_presidents_day(self, month: int, day: int, day_of_week: int) -> bool:
        """
        Check if date is Presidents Day (third Monday in February)
        """
        if month != 2:
            return False
        
        # Third Monday in February
        if day_of_week == 0 and 15 <= day <= 21:
            return True
        
        return False
    
    def _is_thanksgiving_period(self, month: int, day: int, day_of_week: int) -> bool:
        """
        Check if date is in Thanksgiving vacation period (5 days: Wed afternoon to Mon afternoon)
        Thanksgiving is 4th Thursday in November
        Vacation period: Wednesday afternoon through Monday afternoon (5 days total)
        """
        if month != 11:
            return False
        
        # Find 4th Thursday in November
        # Thursday = 3 (0=Monday, 3=Thursday)
        if day_of_week == 3 and 22 <= day <= 28:
            # This is Thanksgiving Thursday
            # Vacation period is Wed afternoon to Mon afternoon (day-1 to day+4)
            return True
        
        # Check if we're in the vacation window around Thanksgiving
        # Approximate: Nov 21-29 area (expanded for 5-day vacation)
        if 21 <= day <= 29:
            # Check if this is within 5 days of Thanksgiving Thursday
            for check_day in range(22, 29):
                check_dow = self._get_day_of_week_for_date(self.year, 11, check_day)
                if check_dow == 3:  # Found Thanksgiving Thursday
                    # Vacation is Wed afternoon to Mon afternoon (day-1 to day+4)
                    if check_day - 1 <= day <= check_day + 4:
                        return True
        
        return False
    
    def _generate_vacations(self, year: int):
        """
        Generate the vacation list for a given year.
        Each vacation is (start_day, duration_days, vacation_type).
        Called once per year at the start of the year.
        
        Vacation types:
        - Summer: 21-28 days, July 1 - Aug 5 start (100% probability)
        - Christmas: Sunday before Xmas to Dec 31 (50% probability)
        - Thanksgiving: Wednesday before Thanksgiving, 5 days (50% probability)
        - Labor Day: Holiday + bridge to weekend (40% probability)
        - Presidents Day: Holiday + bridge to weekend (40% probability)
        - Ski: First Saturday of February, 9 days (30% probability)
        - Long weekends: Friday-Sunday, Jan 15 - Dec 15 (25% probability each)
        """
        vacations = []
        
        # Helper: Get day of week for a given day_of_year (0=Monday, 6=Sunday)
        def get_day_of_week(day_of_year):
            jan1_dow = self._get_day_of_week_for_date(year, 1, 1)
            return (jan1_dow + day_of_year - 1) % 7
        
        # Helper: Convert month/day to day_of_year
        def to_day_of_year(month, day):
            days_in_month = [0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
            if year % 4 == 0 and (year % 100 != 0 or year % 400 == 0):
                days_in_month[2] = 29
            return sum(days_in_month[:month]) + day
        
        # Helper: Find nth weekday of month (e.g., 4th Thursday of November)
        def find_nth_weekday(month, weekday, n):
            first_day = to_day_of_year(month, 1)
            first_dow = get_day_of_week(first_day)
            days_to_first = (weekday - first_dow) % 7
            day_of_month = 1 + days_to_first + (n - 1) * 7
            return to_day_of_year(month, day_of_month)
        
        # 1. SUMMER VACATION (100%): 21-28 days, starting July 1 - Aug 5
        summer_start = np.random.randint(182, 218)
        summer_duration = np.random.randint(21, 29)
        vacations.append((summer_start, summer_duration, 'summer'))
        
        # 2. CHRISTMAS VACATION (50%): Sunday before Xmas to Dec 31
        if np.random.random() < 0.50:
            xmas_day = to_day_of_year(12, 25)
            xmas_dow = get_day_of_week(xmas_day)
            days_back = (xmas_dow + 1) % 7
            xmas_start = xmas_day - days_back
            xmas_end = to_day_of_year(12, 31)
            xmas_duration = xmas_end - xmas_start + 1
            vacations.append((xmas_start, xmas_duration, 'christmas'))
        
        # 3. THANKSGIVING VACATION (50%): Wednesday before Thanksgiving, 5 days
        if np.random.random() < 0.50:
            thanksgiving_day = find_nth_weekday(11, 3, 4)
            thanksgiving_start = thanksgiving_day - 1
            thanksgiving_duration = 5
            vacations.append((thanksgiving_start, thanksgiving_duration, 'thanksgiving'))
        
        # 4. LABOR DAY VACATION (40%): First Monday of September + bridge to weekend
        if np.random.random() < 0.40:
            labor_day = find_nth_weekday(9, 0, 1)
            labor_start = labor_day
            labor_duration = 7
            vacations.append((labor_start, labor_duration, 'labor_day'))
        
        # 5. PRESIDENTS DAY VACATION (40%): 3rd Monday of February + bridge to weekend
        if np.random.random() < 0.40:
            presidents_day = find_nth_weekday(2, 0, 3)
            presidents_start = presidents_day
            presidents_duration = 7
            vacations.append((presidents_start, presidents_duration, 'presidents_day'))
        
        # 6. SKI VACATION (30%): First Saturday of February, 9 days
        if np.random.random() < 0.30:
            ski_start = find_nth_weekday(2, 5, 1)
            ski_duration = 9
            vacations.append((ski_start, ski_duration, 'ski'))
        
        # 7. LONG WEEKENDS (25% each): Friday-Sunday, Jan 15 - Dec 15
        jan15 = to_day_of_year(1, 15)
        dec15 = to_day_of_year(12, 15)
        jan15_dow = get_day_of_week(jan15)
        days_to_friday = (4 - jan15_dow) % 7
        first_friday = jan15 + days_to_friday
        
        friday = first_friday
        while friday <= dec15 - 2:
            weekend_start = friday
            weekend_end = friday + 3
            
            overlaps = False
            for start, duration, _ in vacations:
                vac_end = start + duration
                if weekend_start < vac_end and weekend_end > start:
                    overlaps = True
                    break
            
            if not overlaps and np.random.random() < 0.25:
                vacations.append((friday, 3, 'long_weekend'))
            
            friday += 7
        
        # Sort vacations by start day
        vacations.sort(key=lambda x: x[0])
        
        return vacations
    
    def _check_vacation_status(self):
        """
        Check if currently in any vacation and calculate hours until return.
        Sets: vacation_mode, hours_until_return, vacation_type, vacation_just_started, vacation_just_ended
        """
        # Store previous state for transition detection
        self._prev_vacation_mode = self.vacation_mode
        
        # Check each vacation in the list
        for start_day, duration_days, vac_type in self.vacations:
            end_day = start_day + duration_days
            
            if start_day <= self.day_of_year < end_day:
                # We are in this vacation
                self.vacation_mode = True
                self.vacation_type = vac_type
                
                # Calculate hours until end of vacation
                # Days remaining (not including current day) + hours remaining in current day
                days_remaining = end_day - self.day_of_year - 1  # Full days after today
                hours_remaining_today = 24 - self.hour_of_day  # Hours left in current day
                self.hours_until_return = (days_remaining * 24) + hours_remaining_today
                
                # Detect vacation start transition
                if not self._prev_vacation_mode:
                    self.vacation_just_started = True
                else:
                    self.vacation_just_started = False
                self.vacation_just_ended = False
                return
        
        # Not in any vacation
        self.vacation_mode = False
        self.vacation_type = None
        self.hours_until_return = 0
        self.vacation_just_started = False
        
        # Detect vacation end transition
        if self._prev_vacation_mode:
            self.vacation_just_ended = True
        else:
            self.vacation_just_ended = False
    
    def _update_day_of_week_for_new_year(self):
        """
        Update day of week when transitioning to new year
        Ensures logical progression (Dec 31 + 1 day = Jan 1 of next year)
        """
        # Calculate what day of week Jan 1 should be
        # based on Dec 31 of previous year
        if self.day_of_year == 1 and self.year > 2024:
            # Jan 1 should be one day after Dec 31 of previous year
            # This is automatically handled by the day_of_week increment
            pass
            
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None):
        """Reset environment to initial state"""
        
        # CRITICAL: During replay, the callback has already called restore_ppo_snapshot()
        # and set_forced_events_from_cycle() to set up the correct state. SB3 calls reset()
        # between rollouts, which would destroy the carefully restored snapshot state.
        # During replay, just return the current observation without touching any state.
        if getattr(self, 'in_replay', False):
            return self._get_observation(), {}
        
        super().reset(seed=seed)
        
        # Initialize tank temperatures (stratified) - ONLY on first reset
        # After first reset, temperatures persist across episodes for full training duration
        if self._first_reset:
            # Initial condition: all 10 layers initialized to 60°C
            initial_temp = 60.0
            self.layer_temps = np.full(self.tank_layers, initial_temp, dtype=np.float32)
            
        # Time state - Preserve time across episodes for continuous training
        # NOTE: current_step should NOT be reset - it persists across episodes for PPO-update-granularity replay
        # Only initialize on first reset
        if self._first_reset:
            self.current_step = 0
            self.hour_of_day = 0
            self.day_of_week = 0  # 0 = Monday
            self.day_of_year = 1
            self.year = 2024  # Starting year
            self._first_reset = False
        
        # Initialize temperatures using San Jose model
        # Only on first reset — subsequent resets happen between every step (because
        # terminated=True after step 192) and _update_time_and_environment() already
        # handles temperature updates. Calling temp_model.update() here would consume
        # random numbers, desynchronizing the RNG between repeat 0 and replays.
        if not hasattr(self, '_temps_initialized'):
            temps = self.temp_model.update(self.day_of_year, self.hour_of_day)
            self.ambient_temp = temps['ambient_temp']
            self.inlet_water_temp = 10.0  # Override with initial condition
            self.daily_avg_temp = temps['daily_avg_temp']
            self._temps_initialized = True
        
        # Household state
        # Preserve people_state across episode boundaries (SB3 calls reset() every step
        # after first episode since terminated=True). Only initialize on first reset.
        if not hasattr(self, 'people_state') or self._first_reset:
            self.people_state = {}
            for person_id in range(self.num_people):
                self.people_state[person_id] = {
                    'at_home': True,
                    'last_shower_hours': np.random.uniform(8.0, 24.0),
                    'shower_taken_this_step': False,
                    'daily_shower_count': 0,  # Track daily shower count (max 2 per person)
                    'shower_taken_yesterday': False,  # Track if shower was taken previous day
                    'last_shower_elapsed_hours': -5.0,  # Track elapsed hours since last shower (for 4-hour cooldown)
                }
            
        # Appliance state
        # Preserve washer state across episode boundaries if in progress
        washer_in_progress = (hasattr(self, 'washer_loaded') and self.washer_loaded) or                             (hasattr(self, 'washer_running') and self.washer_running) or                             (hasattr(self, 'washer_scheduled_delay') and self.washer_scheduled_delay > 0) or                             (hasattr(self, 'washer_cooldown_hours') and self.washer_cooldown_hours > 0)
        if not washer_in_progress:
            self.washer_loaded = False
            self.washer_hours_loaded = 0.0
            self.washer_running = False
            self.washer_time_remaining = 0.0
            self.washer_load_price = None  # Price when washer was loaded
            self.washer_load_hour = None  # Hour when washer was loaded (for deadline checking)
            self.washer_started_before_peak = False  # Track if started before peak
            self.washer_cooldown_hours = 0.0  # Hours until can load again (3-hour cooldown)
            self.washer_cycle_completed_yesterday = False  # Track if washer cycle was completed previous day
            self.washer_loaded_yesterday = False  # Track if washer was loaded previous day
            
            # Appliance delay scheduling (NEW)
            self.washer_scheduled_delay = 0  # Hours until scheduled start
            self.washer_delay_set_this_step = False  # Track if delay was set this step
            self.washer_frozen_delay = 0  # Frozen delay value (captured at load transition)
        else:
            # Ensure these exist even if preserving state
            if not hasattr(self, 'washer_delay_set_this_step'):
                self.washer_delay_set_this_step = False
        
        # Preserve dishwasher state across episode boundaries if in progress
        dishwasher_in_progress = (hasattr(self, 'dishwasher_loaded') and self.dishwasher_loaded) or                                 (hasattr(self, 'dishwasher_running') and self.dishwasher_running) or                                 (hasattr(self, 'dishwasher_scheduled_delay') and self.dishwasher_scheduled_delay > 0) or                                 (hasattr(self, 'dishwasher_cooldown_hours') and self.dishwasher_cooldown_hours > 0)
        if not dishwasher_in_progress:
            self.dishwasher_loaded = False
            self.dishwasher_hours_loaded = 0.0
            self.dishwasher_running = False
            self.dishwasher_time_remaining = 0.0
            self.dishwasher_load_price = None  # Price when dishwasher was loaded
            self.dishwasher_load_hour = None  # Hour when dishwasher was loaded (for deadline checking)
            self.dishwasher_started_before_peak = False  # Track if started before peak
            self.dishwasher_cooldown_hours = 0.0  # Hours until can load again (3-hour cooldown)
            self.dishwasher_cycle_completed_yesterday = False  # Track if dishwasher cycle was completed previous day
            self.dishwasher_loaded_yesterday = False  # Track if dishwasher was loaded previous day
            
            # Appliance delay scheduling (NEW)
            self.dishwasher_scheduled_delay = 0  # Hours until scheduled start
            self.dishwasher_delay_set_this_step = False  # Track if delay was set this step
            self.dishwasher_frozen_delay = 0  # Frozen delay value (captured at load transition)
        else:
            # Ensure these exist even if preserving state
            if not hasattr(self, 'dishwasher_delay_set_this_step'):
                self.dishwasher_delay_set_this_step = False
            if not hasattr(self, 'dishwasher_frozen_delay'):
                self.dishwasher_frozen_delay = 0
        
        # Initialize daily tracking flags
        # IMPORTANT: Only initialize these on first reset. They are reset daily at hour 0
        # in _simulate_household_activities(). Resetting here would wipe them mid-day
        # since SB3 calls reset() every step (terminated=True after max_steps).
        if not hasattr(self, 'washer_loaded_today'):
            self.washer_loaded_today = False  # Track if washer was loaded today
        if not hasattr(self, 'dishwasher_loaded_today'):
            self.dishwasher_loaded_today = False  # Track if dishwasher was loaded today
        # IMPORTANT: Only initialize these on first reset. They are reset daily at hour 0
        # in _update_time_and_environment(). Resetting here would wipe them mid-day
        # since SB3 calls reset() every step (terminated=True after max_steps).
        if not hasattr(self, 'simultaneous_start_today'):
            self.simultaneous_start_today = False  # Track if both appliances started on same day
        if not hasattr(self, 'washer_started_today'):
            self.washer_started_today = False  # Track if washer started today
        if not hasattr(self, 'dishwasher_started_today'):
            self.dishwasher_started_today = False  # Track if dishwasher started today
        if not hasattr(self, 'washer_start_hour_today'):
            self.washer_start_hour_today = -1  # Hour when washer started today (-1 = not started)
        if not hasattr(self, 'dishwasher_start_hour_today'):
            self.dishwasher_start_hour_today = -1  # Hour when dishwasher started today (-1 = not started)
        
        # Track previous load states to detect transitions (for accurate load counting)
        self.prev_washer_loaded = False  # Previous step's washer_loaded state
        self.prev_dishwasher_loaded = False  # Previous step's dishwasher_loaded state
        
        # Deferred shower queue (for people who defer to next hour)
        self.deferred_showers = defaultdict(list)
        
        # Forced load hours for repeats (workaround for deterministic timing)
        # IMPORTANT: Preserve forced events during replay - reset() is called by SB3
        # between rollouts, but during replay we need to keep the forced events intact
        if not getattr(self, 'in_replay', False):
            self.forced_washer_load_hour = None
            self.forced_dishwasher_load_hour = None
            
            # Forced appliance loads for repeats (list of {appliance, day, hour} dicts)
            self.forced_appliance_loads = []
            self.forced_appliance_load_index = 0
            
            # Forced shower events for repeats (workaround for deterministic timing)
            self.forced_shower_events = []  # List of complete shower event dicts to replay
            self.forced_shower_index = 0  # Current index in forced_shower_events
            
            # Track shower events during PPO cycle for repeat workaround
            self.shower_events_this_cycle = []  # List of complete shower event dicts
        else:
            # During replay: reset indices so forced events replay from the beginning
            self.forced_appliance_load_index = 0
            self.forced_shower_index = 0
            self.shower_events_this_cycle = []
        
        # Vacation system - generate vacations for the year if not already done
        # Vacations are date-based, so they're automatically preserved across episode boundaries
        if not hasattr(self, 'vacations') or self.vacations is None or len(self.vacations) == 0:
            self.vacations = self._generate_vacations(self.year)
        
        # Initialize vacation state (will be updated by _check_vacation_status each step)
        if not hasattr(self, 'vacation_mode'):
            self.vacation_mode = False
        if not hasattr(self, 'hours_until_return'):
            self.hours_until_return = 0
        if not hasattr(self, 'vacation_type'):
            self.vacation_type = None
        self.vacation_just_started = False
        self.vacation_just_ended = False
        if not hasattr(self, '_prev_vacation_mode'):
            self._prev_vacation_mode = False
        
        # Performance tracking
        # IMPORTANT: Cumulative counters must persist across reset() calls since SB3
        # calls reset() every step. Only initialize once via hasattr guards.
        # Operational state (daily accumulators, histories) can reset each episode.
        if not hasattr(self, 'total_energy_cost'):
            self.total_energy_cost = 0.0
        if not hasattr(self, 'total_steps'):
            self.total_steps = 0  # Track total steps for running average
        if not hasattr(self, 'running_avg_daily_cost'):
            self.running_avg_daily_cost = 0.0  # Running average of daily electrical cost
        if not hasattr(self, 'daily_cost_accumulator'):
            self.daily_cost_accumulator = 0.0  # Accumulate cost for current day
        if not hasattr(self, 'comfort_violations'):
            self.comfort_violations = 0
        if not hasattr(self, 'appliance_delays'):
            self.appliance_delays = 0
        if not hasattr(self, 'appliance_failures'):
            self.appliance_failures = 0  # Track 18-hour deadline failures
        
        # Activity tracking (cumulative across entire training)
        if not hasattr(self, 'total_showers'):
            self.total_showers = 0  # Total showers taken
        if not hasattr(self, 'total_washer_cycles'):
            self.total_washer_cycles = 0  # Total washer cycles completed
        if not hasattr(self, 'total_dishwasher_cycles'):
            self.total_dishwasher_cycles = 0  # Total dishwasher cycles completed
        if not hasattr(self, 'total_washer_loads'):
            self.total_washer_loads = 0  # Total washer loads generated
        if not hasattr(self, 'total_dishwasher_loads'):
            self.total_dishwasher_loads = 0  # Total dishwasher loads generated
        if not hasattr(self, 'total_washer_missed'):
            self.total_washer_missed = 0  # Total washer cycles missed (18-hour deadline)
        if not hasattr(self, 'total_dishwasher_missed'):
            self.total_dishwasher_missed = 0  # Total dishwasher cycles missed (18-hour deadline)
        if not hasattr(self, 'total_days'):
            self.total_days = 0  # Total days elapsed (for averaging)
        if not hasattr(self, 'non_vacation_days'):
            self.non_vacation_days = 0  # Days that are not full vacation days (for activity averaging)
        if not hasattr(self, 'total_simultaneous_start_days'):
            self.total_simultaneous_start_days = 0  # Count of days with simultaneous starts
        if not hasattr(self, 'total_both_loaded_days'):
            self.total_both_loaded_days = 0  # Count of days when both appliances were loaded
        if not hasattr(self, 'total_dishwasher_before_washer_days'):
            self.total_dishwasher_before_washer_days = 0  # Count of days when dishwasher started before washer
        
        # Temperature tracking (cumulative across entire training)
        if not hasattr(self, 'total_avg_temp_sum'):
            self.total_avg_temp_sum = 0.0  # Sum of average tank temperatures
        if not hasattr(self, 'total_top_temp_sum'):
            self.total_top_temp_sum = 0.0  # Sum of top layer temperatures
        if not hasattr(self, 'total_bottom_temp_sum'):
            self.total_bottom_temp_sum = 0.0  # Sum of bottom layer temperatures
        if not hasattr(self, 'total_temp_samples'):
            self.total_temp_samples = 0  # Number of temperature samples taken
        
        # History for stability calculations (operational, resets each episode)
        self.temp_history = []
        self.heating_history = []
        
        # History for stability calculations
        self.temp_history = []
        self.heating_history = []
        
        # Initialize steps_since_ppo_update (used in step method)
        self.steps_since_ppo_update = 0
        
        # Initialize event timings dictionary for recording all events during this PPO cycle
        # Only initialize once at the very beginning, then preserve across episodes within the same PPO cycle
        if not hasattr(self, 'ppo_cycle_event_timings'):
            self.ppo_cycle_event_timings = {
                'washer_loads': [],
                'dishwasher_loads': [],
                'shower_events': []
            }
        
        # Track which day of the PPO cycle we're on (0-7 for 8-day cycle)
        # This is used for event recording and replay
        if not hasattr(self, 'ppo_cycle_day'):
            self.ppo_cycle_day = 0  # Will be set properly in step()
        
        # Save snapshot at the beginning of each PPO cycle (for repeat workaround)
        # This captures the state before any appliances are loaded
        # CRITICAL: Only save ONCE per cycle. SB3 calls reset() every step (since terminated=True
        # after step 192), which would overwrite the snapshot mid-cycle. We use a flag to ensure
        # the snapshot is only saved at the true start of each cycle.
        if self.replay_mode and getattr(self, '_need_snapshot_save', True):
            self.save_ppo_snapshot()
            self._need_snapshot_save = False
            # Reset temperature tracking for new PPO cycle
            self.repeat_0_temperatures = []
            self.current_repeat_temperatures = []
            self.repeat_0_random_states = []
        
        # PPO-Update-Granularity Replay state
        # Persistent cold event state (preserved across episode resets for PPO rollout checking)
        # Always initialize - used by callback even when replay_mode is False
        if self._first_reset or not hasattr(self, 'ppo_update_count'):
            self.ppo_update_count = 0  # Total number of PPO updates (not including repeats)
            # Only initialize ppo_snapshot to None if it hasn't been set by save_ppo_snapshot() above
            if not hasattr(self, 'ppo_snapshot') or self.ppo_snapshot is None:
                self.ppo_snapshot = None  # Saved state at PPO update boundary
            # Metrics for tracking replay effectiveness
            self.total_cold_event_cycles = 0  # Total cycles with cold events
            self.solved_cold_event_cycles = 0  # Cycles where cold event was fixed after replay
            self.total_repeats_for_cold_events = 0  # Total repeats across all cold events
            self.repeats_per_cold_event = []  # Track repeats for each cold event individually
            self.cold_event_in_ppo_rollout = False  # Whether a cold event occurred in current PPO rollout
            self.cold_shower_in_ppo_rollout = False  # Whether cold event was a shower
            self.washer_cold_event_in_ppo_rollout = False  # Whether cold event was a washer
            self.dishwasher_cold_event_in_ppo_rollout = False  # Whether cold event was a dishwasher
            self.cold_shower_temp_shortfall_rollout = 0.0  # Temperature shortfall for cold shower
            
            # Track worst cold event by category in current PPO rollout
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
        
        if self.replay_mode:
            # Reset per-episode replay state (keep ppo_snapshot across resets for replay)
            self.cold_event_in_ppo_cycle = False  # Whether a cold event occurred in current PPO cycle
            self.cold_shower_in_ppo_cycle = False  # Whether cold event was a shower
            self.washer_cold_event_in_ppo_cycle = False  # Whether cold event was a washer
            self.dishwasher_cold_event_in_ppo_cycle = False  # Whether cold event was a dishwasher
            self.cold_shower_temp_shortfall = 0.0  # Temperature shortfall for cold shower (for debug output)
            self.steps_since_ppo_update = 0  # Steps since last PPO update (for snapshot timing)
            self.in_replay = False  # Set by callback when replaying a PPO cycle
            self.replay_repeat_count = 0  # Current repeat count during replay (set by callback)
            # Previous cycle's cold event flags (saved before clearing at cycle boundary)
            self.prev_cycle_cold_event = False
            self.prev_cycle_cold_shower = False
            self.prev_cycle_washer_cold = False
            self.prev_cycle_dishwasher_cold = False
            self.prev_cycle_shortfall = 0.0
            self.prev_cycle_hour = 0
        
        return self._get_observation(), {}
        
    def set_forced_load_hours(self, washer_hour=None, dishwasher_hour=None):
        """Set forced load hours for repeats (workaround for deterministic appliance timing).
        If set, appliances will load at these specific hours instead of using random generation."""
        self.forced_washer_load_hour = washer_hour
        self.forced_dishwasher_load_hour = dishwasher_hour
    
    def clear_forced_load_hours(self):
        """Clear forced load hours to resume normal random generation."""
        self.forced_washer_load_hour = None
        self.forced_dishwasher_load_hour = None
    
    def set_forced_shower_events(self, shower_events):
        """Set forced shower events for repeats (workaround for deterministic shower timing).
        shower_events: list of complete shower event dicts with all details (person_id, desired_temp, water_usage, etc)."""
        self.forced_shower_events = shower_events
        self.forced_shower_index = 0
    
    def clear_forced_shower_events(self):
        """Clear forced shower events to resume normal random generation."""
        self.forced_shower_events = []
        self.forced_shower_index = 0
    
    def record_appliance_load_event(self, appliance_type, day_of_cycle, hour_of_day):
        """Record when an appliance loads during the PPO cycle.
        appliance_type: 'washer' or 'dishwasher'
        day_of_cycle: 0-7 (which day of the 8-day cycle)
        hour_of_day: 0-23 (which hour of the day)"""
        if not hasattr(self, 'ppo_cycle_event_timings'):
            self.ppo_cycle_event_timings = {}
        
        key = f"{appliance_type}_loads"
        if key not in self.ppo_cycle_event_timings:
            self.ppo_cycle_event_timings[key] = []
        
        self.ppo_cycle_event_timings[key].append({
            'appliance': appliance_type,
            'day': day_of_cycle,
            'hour': hour_of_day
        })
    
    def record_shower_event(self, person_id, day_of_cycle, hour_of_day, shower_data):
        """Record a shower event during the PPO cycle.
        shower_data: dict with desired_temp, total_water_used, hot_water_used, hot_water_ratio, actual_temp"""
        if not hasattr(self, 'ppo_cycle_event_timings'):
            self.ppo_cycle_event_timings = {}
        
        key = "shower_events"
        if key not in self.ppo_cycle_event_timings:
            self.ppo_cycle_event_timings[key] = []
        
        self.ppo_cycle_event_timings[key].append({
            'person_id': person_id,
            'day': day_of_cycle,
            'hour': hour_of_day,
            'desired_temp': shower_data['desired_temp'],
            'total_water_used': shower_data['total_water_used'],
            'hot_water_used': shower_data['hot_water_used'],
            'hot_water_ratio': shower_data['hot_water_ratio'],
            'actual_temp': shower_data['actual_temp'],
            'cold_water_temp': shower_data.get('cold_water_temp', self.inlet_water_temp)
        })
    
    def set_forced_events_from_cycle(self, event_timings):
        """Set forced events (appliance loads and showers) from a recorded PPO cycle.
        This enables deterministic replay of the exact same events."""
        if not hasattr(self, 'ppo_cycle_event_timings'):
            self.ppo_cycle_event_timings = {}
        
        self.ppo_cycle_event_timings = event_timings
        self.forced_appliance_loads = event_timings.get('washer_loads', []) + event_timings.get('dishwasher_loads', [])
        self.forced_shower_events = event_timings.get('shower_events', [])
        self.forced_appliance_load_index = 0
        self.forced_shower_index = 0
        
    def clear_forced_events(self):
        """Clear all forced events to resume normal random generation."""
        self.ppo_cycle_event_timings = {}
        self.forced_appliance_loads = []
        self.forced_shower_events = []
        self.forced_appliance_load_index = 0
        self.forced_shower_index = 0
        
    def _get_observation(self) -> np.ndarray:
        """Get current observation vector (40 elements - updated from 34)"""
        # Calculate derived temperatures
        avg_tank_temp = np.mean(self.layer_temps)
        top_tank_temp = np.mean(self.layer_temps[-2:])  # Top 2 layers
        bottom_tank_temp = np.mean(self.layer_temps[:2])  # Bottom 2 layers
        
        # Get current electricity price
        current_price = self.electricity_prices[self.hour_of_day]
        
        # Build observation vector
        obs = []
        
        # Tank temperatures (3)
        obs.extend([avg_tank_temp, top_tank_temp, bottom_tank_temp])
        
        # Environmental conditions (3) - added season
        obs.extend([self.ambient_temp, self.inlet_water_temp, float(self._get_season())])
        
        # Time and scheduling (5)
        obs.extend([
            self.hour_of_day, self.day_of_week, self.day_of_year,
            current_price, float(self.vacation_mode)
        ])
        
        # Household members (16 - 4 per person)
        for person_id in range(self.num_people):
            person = self.people_state[person_id]
            desired_temp = self._get_desired_shower_temp(person_id)
            shower_prob = self._calculate_shower_probability(person_id)
            
            obs.extend([
                float(not self.vacation_mode),
                shower_prob,
                desired_temp,
                person['last_shower_hours']
            ])
            
        # Appliances (6) - removed deadline risk indicators to match specification
        obs.extend([
            float(self.washer_loaded),
            self.washer_hours_loaded,
            float(self.dishwasher_loaded), 
            self.dishwasher_hours_loaded,
            float(self.washer_running),
            float(self.dishwasher_running)
        ])
        
        # Previous day activity history (6) - NEW
        for person_id in range(self.num_people):
            person = self.people_state[person_id]
            obs.extend([float(person.get('shower_taken_yesterday', False))])
        
        obs.extend([
            float(self.washer_loaded_yesterday),
            float(self.dishwasher_loaded_yesterday)
        ])
        
        # Vacation and Return Planning (1)
        obs.extend([self.hours_until_return])
        
        return np.array(obs, dtype=np.float32)
        
    def _get_season(self) -> int:
        """
        Calculate current season based on day of year
        
        Returns:
            0: Winter (Dec-Feb)
            1: Spring (Mar-May) 
            2: Summer (Jun-Aug)
            3: Fall (Sep-Nov)
        """
        # Approximate month from day of year
        month = ((self.day_of_year - 1) // 30) + 1
        month = min(12, max(1, month))
        
        if month in [12, 1, 2]:  # December, January, February
            return 0  # Winter
        elif month in [3, 4, 5]:  # March, April, May
            return 1  # Spring
        elif month in [6, 7, 8]:  # June, July, August
            return 2  # Summer
        else:  # September, October, November
            return 3  # Fall
    
    def _get_desired_shower_temp(self, person_id: int) -> float:
        """Calculate desired shower temperature for person based on season and ambient temp"""
        profile = self.people_profiles[person_id]
        base_temp = profile['base_shower_temp']
        
        # Seasonal adjustment
        season = self._get_season()
        seasonal_adj = {0: +2.0, 1: 0.0, 2: -1.5, 3: +1.0}  # Winter, Spring, Summer, Fall
        
        # Ambient temperature influence (warmer outside = cooler showers preferred)
        temp_adj = max(-2.0, min(2.0, (20 - self.ambient_temp) * 0.1))
        
        return base_temp + seasonal_adj[season] + temp_adj
        
    def _calculate_shower_probability(self, person_id: int) -> float:
        """Calculate probability of person taking shower in next hour"""
        profile = self.people_profiles[person_id]
        person_state = self.people_state[person_id]
        
        if self.vacation_mode:
            return 0.0
            
        # Time-based probability (refined distribution)
        if 6 <= self.hour_of_day <= 9:  # Morning (6-9 AM)
            base_prob = profile['morning_prob'] * 0.5
        elif self.hour_of_day == 18:  # Early evening (6 PM)
            base_prob = profile['evening_prob'] * 0.15
        elif 19 <= self.hour_of_day <= 22:  # Late evening (7-10 PM)
            base_prob = profile['evening_prob'] * 0.45
        elif self.hour_of_day == 1:  # 1 AM
            base_prob = 0.005
        elif self.hour_of_day == 2:  # 2 AM
            base_prob = 0.003
        elif self.hour_of_day == 3:  # 3 AM
            base_prob = 0.001
        elif self.hour_of_day == 4:  # 4 AM
            base_prob = 0.005
        else:
            base_prob = 0.01  # Off-peak hours
            
        # Weekend adjustment
        if self.day_of_week >= 5:
            base_prob *= 1.2
            
        # Time since last shower (hygiene necessity)
        hours_since = person_state['last_shower_hours']
        if hours_since > 24:
            base_prob *= min(3.0, 1 + (hours_since - 24) / 24)
        
        # Previous day shower adjustment (UPDATED: ±25% / -20%)
        if person_state['shower_taken_yesterday']:
            # Took shower yesterday: decrease probability by 20%
            base_prob *= 0.80
        else:
            # Didn't take shower yesterday: increase probability by 25%
            base_prob *= 1.25
            
        return min(1.0, base_prob)
        
    def _simulate_thermal_dynamics(self, heating_action: int):
        """
        Simulate realistic thermal dynamics in stratified tank.
        Uses 10 substeps (6 minutes each = 1 hour total) for numerical stability.
        
        Order of operations per substep:
        1. Heating (if active) - exponential distribution from bottom
        2. Buoyancy + Convection - mix unstable stratification
        3. Conduction - bidirectional heat transfer between layers
        4. Heat Loss - thermal leakage to ambient
        """
        
        # Run 10 substeps (6 minutes each = 1 hour total)
        for substep in range(self.substeps):
            # INTRA-SUBSTEP SAFETY CHECK: Stop heating if any layer exceeds 75°C
            if heating_action > 0 and np.max(self.layer_temps) > 75.0:
                heating_action = 0
            
            # 1. HEATING: Distribute energy to layers (if heating_action > 0)
            if heating_action > 0:
                power_levels = [0, 1000, 2000, 3000, 4000]  # Watts
                heating_power = power_levels[heating_action] * self.heating_efficiency
                energy_added = heating_power * self.dt * 3600  # J per substep
                
                # Exponential decay distribution: k * 1.3^-(x+1), k = 0.32346
                # Layer 0 (bottom): 24.88%, Layer 1: 19.14%, etc.
                distribution = [0.248818, 0.191398, 0.147230, 0.113254, 0.087118, 
                               0.067014, 0.051549, 0.039653, 0.030502, 0.023463]
                layer_mass = self.layer_volume * self.water_density / 1000  # kg
                
                for i in range(min(self.tank_layers, len(distribution))):
                    temp_increase = (energy_added * distribution[i]) / (layer_mass * self.c_water)
                    self.layer_temps[i] += temp_increase
            
            # 2. BUOYANCY + CONVECTION: Mix unstable stratification
            buoyancy_mixing_rate = 2.0  # per hour
            convection_rate = 1.5  # per hour
            
            # Buoyancy mixing (hot below cold = unstable, mix them)
            for i in range(self.tank_layers - 1):
                if self.layer_temps[i] > self.layer_temps[i + 1]:
                    temp_diff = self.layer_temps[i] - self.layer_temps[i + 1]
                    mixing_fraction = buoyancy_mixing_rate * self.dt * min(1.0, temp_diff / 2.5)
                    
                    avg_temp = (self.layer_temps[i] + self.layer_temps[i + 1]) / 2.0
                    self.layer_temps[i] = self.layer_temps[i] * (1 - mixing_fraction) + avg_temp * mixing_fraction
                    self.layer_temps[i + 1] = self.layer_temps[i + 1] * (1 - mixing_fraction) + avg_temp * mixing_fraction
            
            # Convection currents (upward heat transfer when hot below cold)
            for i in range(self.tank_layers - 1):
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
                temp_diff = self.layer_temps[i] - self.ambient_temp
                heat_loss_watts = heat_loss_coefficient * surface_area_per_layer * temp_diff
                heat_loss_joules = heat_loss_watts * self.dt * 3600
                layer_mass = self.layer_volume * self.water_density / 1000
                temp_drop = heat_loss_joules / (layer_mass * self.c_water)
                self.layer_temps[i] -= temp_drop
        
        # No temperature clipping - allow unlimited heating/cooling for physics accuracy
        
    def _simulate_water_usage(self, usage_liters: float):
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
            self.layer_temps[0] = self.inlet_water_temp
        
        # Step 2: Handle partial layer (mixing)
        if partial_layer > 0:
            old_temps = self.layer_temps.copy()
            for i in range(self.tank_layers):
                if i == 0:
                    # Bottom layer: mix with inlet water
                    self.layer_temps[0] = (
                        old_temps[0] * (1 - partial_layer) +
                        self.inlet_water_temp * partial_layer
                    )
                else:
                    # Other layers: mix with layer below
                    self.layer_temps[i] = (
                        old_temps[i] * (1 - partial_layer) +
                        old_temps[i - 1] * partial_layer
                    )
                
    def _simulate_household_activities(self):
        """Simulate household member activities and appliance usage"""
        shower_events = []
        appliance_events = []
        
        # Track if loads are generated this step
        washer_load_generated = False
        dishwasher_load_generated = False
        
        # VACATION MODE: No activities during vacation (people are away)
        if self.vacation_mode:
            return shower_events, appliance_events, washer_load_generated, dishwasher_load_generated
        
        # Simulate showers with realistic constraints
        # Constraint 1: Only 2 showers available (persons 0&1 share one, persons 2&3 share another)
        # Constraint 2: Maximum 2 showers per person per day (max 8 total daily)
        # Constraint 3: If 2 people from same group want to shower, one defers to next hour
        
        # Initialize daily shower counts at start of day
        if self.hour_of_day == 0:
            for person_id in range(self.num_people):
                if 'daily_shower_count' not in self.people_state[person_id]:
                    self.people_state[person_id]['daily_shower_count'] = 0
                else:
                    # Update previous day shower status before resetting daily count
                    self.people_state[person_id]['shower_taken_yesterday'] = (
                        self.people_state[person_id]['daily_shower_count'] > 0
                    )
                    self.people_state[person_id]['daily_shower_count'] = 0  # Reset for new day
            
            # Update previous day appliance loading status at start of new day
            # Track if appliances were loaded at any point during the previous day
            self.washer_loaded_yesterday = getattr(self, 'washer_loaded_today', False)
            self.dishwasher_loaded_yesterday = getattr(self, 'dishwasher_loaded_today', False)
            
            # Reset today's loading flags and counters
            self.washer_loaded_today = False
            self.dishwasher_loaded_today = False
        
        # Group people by shared showers
        shower_groups = [(0, 1), (2, 3)]  # (persons 0&1 share shower 1), (persons 2&3 share shower 2)
        
        # Collect ALL forced shower events for this hour (there may be multiple)
        forced_shower_events_this_hour = []
        if self.forced_shower_events:
            day_of_cycle = self.ppo_cycle_day  # 0-7
            while self.forced_shower_index < len(self.forced_shower_events):
                event = self.forced_shower_events[self.forced_shower_index]
                if event.get('day') == day_of_cycle and event.get('hour') == self.hour_of_day:
                    forced_shower_events_this_hour.append(event)
                    self.forced_shower_index += 1
                else:
                    break  # Events are ordered chronologically, no more for this hour
        
        for group in shower_groups:
            # Check if anyone in this group wants to shower
            group_candidates = []
            
            # If we're in forced shower mode OR in replay, only process forced showers, skip random generation.
            # During replay with empty forced_shower_events, repeat 0 had no showers, so skip generation entirely.
            if self.forced_shower_events or getattr(self, 'in_replay', False):
                # Forced shower mode - find forced shower for this group
                forced_shower_event = None
                for evt in forced_shower_events_this_hour:
                    if evt['person_id'] in group:
                        forced_shower_event = evt
                        break
                
                # Forced shower mode - only process forced showers for this group
                if forced_shower_event is not None:
                    person_id = forced_shower_event['person_id']
                    person_state = self.people_state[person_id]
                    
                    # BYPASS all constraints for forced showers during replay.
                    # The shower DID happen in repeat 0, so it MUST happen in all repeats.
                    # Person state (daily_shower_count, shower_taken_this_step) can
                    # diverge between repeats due to different model actions, but the shower
                    # timing must remain identical.
                    
                    # Keep from repeat 0: person_id, desired_temp, total_shower_water, timing
                    # Recalculate from current tank state: mixing ratio, hot water used, effective temp
                    desired_temp = forced_shower_event['desired_temp']
                    total_shower_water = forced_shower_event['total_water_used']
                    actual_shower_temp = np.mean(self.layer_temps[-2:])  # Current tank temp
                    
                    # Recalculate mixing from current tank temperature
                    if actual_shower_temp > desired_temp:
                        cold_water_temp = self.inlet_water_temp
                        temp_diff = actual_shower_temp - cold_water_temp
                        if temp_diff > 0.1:
                            hot_water_ratio = (desired_temp - cold_water_temp) / temp_diff
                            hot_water_ratio = max(0.0, min(1.0, hot_water_ratio))
                        else:
                            hot_water_ratio = 1.0
                        actual_hot_water_used = total_shower_water * hot_water_ratio
                        effective_shower_temp = desired_temp
                    else:
                        actual_hot_water_used = total_shower_water
                        hot_water_ratio = 1.0
                        effective_shower_temp = actual_shower_temp
                    
                    # Simulate hot water usage from tank
                    self._simulate_water_usage(actual_hot_water_used)
                    
                    # Record event with saved information
                    shower_events.append({
                        'person_id': person_id,
                        'desired_temp': desired_temp,
                        'total_water_used': total_shower_water,
                        'hot_water_used': actual_hot_water_used,
                        'hot_water_ratio': hot_water_ratio,
                        'available_temp': actual_shower_temp,
                        'actual_temp': effective_shower_temp,
                        'cold_water_temp': self.inlet_water_temp,
                        'forced': True  # Mark as forced replay
                    })
                    
                    # Record for replay verification
                    if hasattr(self, 'replay_actual_events'):
                        self.replay_actual_events['shower_events'].append({
                            'person_id': person_id,
                            'day': self.ppo_cycle_day,
                            'hour': self.hour_of_day,
                            'hot_water_used': actual_hot_water_used,
                            'total_water_used': total_shower_water,
                            'desired_temp': desired_temp
                        })
                    
                    # Update person state
                    person_state['last_shower_hours'] = 0.0
                    person_state['shower_taken_this_step'] = True
                    person_state['daily_shower_count'] = person_state.get('daily_shower_count', 0) + 1
                    person_state['last_shower_elapsed_hours'] = 0.0
                
                # Skip normal shower generation for this group when in forced mode
                continue
            
            # Normal random shower generation
            for person_id in group:
                person_state = self.people_state[person_id]
                
                # Check all constraints
                if (not person_state['shower_taken_this_step'] and
                    person_state.get('daily_shower_count', 0) < 2 and  # Max 2 showers per person per day
                    person_state.get('last_shower_elapsed_hours', -5.0) >= (6.0 if person_state.get('daily_shower_count', 0) >= 1 else 0.0)):  # 6-hour cooldown before second shower
                    
                    shower_prob = self._calculate_shower_probability(person_id)
                    if np.random.random() < shower_prob:
                        group_candidates.append((person_id, shower_prob))
            
            # If multiple people want to shower, handle conflict
            if len(group_candidates) > 1:
                # Sort by probability (highest first)
                group_candidates.sort(key=lambda x: x[1], reverse=True)
                
                # Person with highest probability showers now
                person_id = group_candidates[0][0]
                
                # Other candidates defer to next hour
                for defer_person_id, _ in group_candidates[1:]:
                    # Mark them as wanting to shower next hour
                    # Store in a deferred shower queue
                    if not hasattr(self, 'deferred_showers'):
                        self.deferred_showers = defaultdict(list)
                    self.deferred_showers[defer_person_id].append(self.hour_of_day + 1)
            elif len(group_candidates) == 1:
                person_id = group_candidates[0][0]
            else:
                # No one wants to shower
                continue
            
            # Person takes shower
            profile = self.people_profiles[person_id]
            desired_temp = self._get_desired_shower_temp(person_id)
            
            # Variable water usage using Beta distribution
            # Beta(α=1.5, β=8.0) gives right-skewed distribution
            # Range: 20-80L, Mean: ~30L, Median: ~28L
            # Most showers: 20-35L, Occasional long showers: up to 80L
            beta_sample = np.random.beta(1.5, 8.0)  # Returns value in [0, 1]
            total_shower_water = 20 + (80 - 20) * beta_sample  # Total water used for shower
            
            # CRITICAL FIX: Record temperature BEFORE water usage
            # This represents the actual temperature of water available for the shower
            actual_shower_temp = np.mean(self.layer_temps[-2:])  # Top temperature before mixing
            
            # REALISTIC SHOWER MIXING: Calculate actual hot water usage
            # When hot water is hotter than desired, person mixes cold water to reach desired temp
            # Using mixing equation: desired_temp = (hot_water_ratio * hot_temp) + (cold_water_ratio * cold_temp)
            # where hot_water_ratio + cold_water_ratio = 1
            
            if actual_shower_temp > desired_temp:
                # Person will mix cold water to reach desired temperature
                # Solve for hot water ratio: hot_ratio = (desired - cold) / (hot - cold)
                cold_water_temp = self.inlet_water_temp
                
                # Prevent division by zero and handle edge cases
                temp_diff = actual_shower_temp - cold_water_temp
                if temp_diff > 0.1:  # Minimum temperature difference for mixing
                    hot_water_ratio = (desired_temp - cold_water_temp) / temp_diff
                    hot_water_ratio = max(0.0, min(1.0, hot_water_ratio))  # Clamp to [0, 1]
                else:
                    hot_water_ratio = 1.0  # Use all hot water if temps are too close
                
                # Calculate actual hot water usage
                actual_hot_water_used = total_shower_water * hot_water_ratio
                
                # The person gets their desired temperature by mixing
                effective_shower_temp = desired_temp
            else:
                # Hot water is at or below desired temperature - use all hot water
                actual_hot_water_used = total_shower_water
                hot_water_ratio = 1.0
                effective_shower_temp = actual_shower_temp
            
            # Simulate hot water usage from tank (only the hot water portion)
            self._simulate_water_usage(actual_hot_water_used)
            
            # Record event with comprehensive shower information
            shower_events.append({
                'hour': self.hour_of_day,
                'person_id': person_id,
                'desired_temp': desired_temp,
                'total_water_used': total_shower_water,  # Total water for shower (hot + cold)
                'hot_water_used': actual_hot_water_used,  # Actual hot water from tank
                'hot_water_ratio': hot_water_ratio,  # Fraction of hot water in mix
                'available_temp': actual_shower_temp,  # Temperature available from tank
                'actual_temp': effective_shower_temp,  # Temperature person actually experiences
                'cold_water_temp': self.inlet_water_temp  # Cold water temperature used for mixing
            })
            
            # Track shower for repeat workaround (with day information)
            day_of_cycle = self.ppo_cycle_day
            shower_data = {
                'desired_temp': desired_temp,
                'total_water_used': total_shower_water,
                'hot_water_used': actual_hot_water_used,
                'hot_water_ratio': hot_water_ratio,
                'available_temp': actual_shower_temp,
                'actual_temp': effective_shower_temp,
                'cold_water_temp': self.inlet_water_temp
            }
            self.record_shower_event(person_id, day_of_cycle, self.hour_of_day, shower_data)
            
            self.shower_events_this_cycle.append({
                'hour': self.hour_of_day,
                'person_id': person_id,
                'desired_temp': desired_temp,
                'total_water_used': total_shower_water,
                'hot_water_used': actual_hot_water_used,
                'hot_water_ratio': hot_water_ratio,
                'available_temp': actual_shower_temp,
                'actual_temp': effective_shower_temp,
                'cold_water_temp': self.inlet_water_temp
            })
            
            # Increment total shower counter (only during first pass, not replays)
            if not getattr(self, 'in_replay', False):
                self.total_showers += 1
            
            # Update person state
            person_state = self.people_state[person_id]
            person_state['last_shower_hours'] = 0.0
            person_state['shower_taken_this_step'] = True
            person_state['daily_shower_count'] = person_state.get('daily_shower_count', 0) + 1
            person_state['last_shower_elapsed_hours'] = 0.0  # Reset elapsed time since last shower
        
        # Check for deferred showers that should happen this hour
        # IMPORTANT: Skip deferred shower processing during forced replay mode
        # Deferred showers from repeat 0 are already captured in forced_shower_events
        deferred_to_shower = []
        if not self.forced_shower_events and not getattr(self, 'in_replay', False):
            for person_id, deferred_hours in list(self.deferred_showers.items()):
                if self.hour_of_day in deferred_hours:
                    deferred_to_shower.append(person_id)
                    self.deferred_showers[person_id].remove(self.hour_of_day)
        
        # Process deferred showers (they get priority since they were deferred)
        for person_id in deferred_to_shower:
            person_state = self.people_state[person_id]
            
            # Check if they can still shower
            if (not person_state['shower_taken_this_step'] and
                person_state.get('daily_shower_count', 0) < 2 and
                person_state.get('last_shower_elapsed_hours', -5.0) >= 4.0):  # 4-hour cooldown (fixed)
                
                # Determine which group this person belongs to
                group = (0, 1) if person_id in (0, 1) else (2, 3)
                other_person = group[1] if person_id == group[0] else group[0]
                
                # Check if other person in group is showering this hour
                other_showering = self.people_state[other_person].get('shower_taken_this_step', False)
                
                if not other_showering:
                    # Can shower now
                    profile = self.people_profiles[person_id]
                    desired_temp = self._get_desired_shower_temp(person_id)
                    
                    beta_sample = np.random.beta(1.5, 8.0)
                    total_shower_water = 20 + (80 - 20) * beta_sample
                    
                    actual_shower_temp = np.mean(self.layer_temps[-2:])
                    
                    if actual_shower_temp > desired_temp:
                        cold_water_temp = self.inlet_water_temp
                        temp_diff = actual_shower_temp - cold_water_temp
                        if temp_diff > 0.1:
                            hot_water_ratio = (desired_temp - cold_water_temp) / temp_diff
                            hot_water_ratio = max(0.0, min(1.0, hot_water_ratio))
                        else:
                            hot_water_ratio = 1.0
                        actual_hot_water_used = total_shower_water * hot_water_ratio
                        effective_shower_temp = desired_temp
                    else:
                        actual_hot_water_used = total_shower_water
                        hot_water_ratio = 1.0
                        effective_shower_temp = actual_shower_temp
                    
                    self._simulate_water_usage(actual_hot_water_used)
                    
                    shower_events.append({
                        'hour': self.hour_of_day,
                        'person_id': person_id,
                        'desired_temp': desired_temp,
                        'total_water_used': total_shower_water,
                        'hot_water_used': actual_hot_water_used,
                        'hot_water_ratio': hot_water_ratio,
                        'available_temp': actual_shower_temp,
                        'actual_temp': effective_shower_temp,
                        'cold_water_temp': self.inlet_water_temp,
                        'deferred': True  # Mark as deferred shower
                    })
                    
                    # Track deferred shower for repeat workaround (with day information)
                    day_of_cycle = self.ppo_cycle_day
                    shower_data = {
                        'desired_temp': desired_temp,
                        'total_water_used': total_shower_water,
                        'hot_water_used': actual_hot_water_used,
                        'hot_water_ratio': hot_water_ratio,
                        'available_temp': actual_shower_temp,
                        'actual_temp': effective_shower_temp,
                        'cold_water_temp': self.inlet_water_temp
                    }
                    self.record_shower_event(person_id, day_of_cycle, self.hour_of_day, shower_data)
                    
                    self.shower_events_this_cycle.append({
                        'hour': self.hour_of_day,
                        'person_id': person_id,
                        'desired_temp': desired_temp,
                        'total_water_used': total_shower_water,
                        'hot_water_used': actual_hot_water_used,
                        'hot_water_ratio': hot_water_ratio,
                        'available_temp': actual_shower_temp,
                        'actual_temp': effective_shower_temp,
                        'cold_water_temp': self.inlet_water_temp,
                        'deferred': True
                    })
                    
                    # Increment total shower counter (only during first pass, not replays)
                    if not getattr(self, 'in_replay', False):
                        self.total_showers += 1
                    
                    person_state['last_shower_hours'] = 0.0
                    person_state['shower_taken_this_step'] = True
                    person_state['daily_shower_count'] = person_state.get('daily_shower_count', 0) + 1
                    person_state['last_shower_hour'] = self.hour_of_day
        
        # APPLIANCE LOADING: No appliances can be loaded during vacation (no one home)
        # This prevents the PPO model from starting appliances during vacation
        
        # During forced replay: pre-clear blocking state if a forced load is due this step
        # Different delay actions during replay can cause the appliance to still be running/cooling
        # when the next forced load is scheduled. We must force-clear to maintain event timing.
        if self.forced_appliance_loads:
            day_of_cycle = self.ppo_cycle_day
            for load in self.forced_appliance_loads:
                if load['day'] == day_of_cycle and load['hour'] == self.hour_of_day:
                    if load.get('appliance') == 'washer' and (self.washer_loaded or self.washer_running or self.washer_cooldown_hours > 0):
                        self.washer_loaded = False
                        self.washer_running = False
                        self.washer_time_remaining = 0.0
                        self.washer_cooldown_hours = 0.0
                    elif load.get('appliance') == 'dishwasher' and (self.dishwasher_loaded or self.dishwasher_running or self.dishwasher_cooldown_hours > 0):
                        self.dishwasher_loaded = False
                        self.dishwasher_running = False
                        self.dishwasher_time_remaining = 0.0
                        self.dishwasher_cooldown_hours = 0.0
        
        # Randomly load appliances with time-based probabilities (only when NOT on vacation)
        # WASHER: 20% between 5pm-10pm on weekdays, 25% between 9am-10pm on weekends
        # Cannot load if in cooldown period (3 hours after completion)
        if not self.vacation_mode and not self.washer_loaded_today and not self.washer_loaded and not self.washer_running and self.washer_cooldown_hours <= 0:
            # Check if we should load at forced hour (for repeat workaround)
            if self.forced_appliance_loads:
                # Check if there's a forced washer load at this day/hour
                day_of_cycle = self.ppo_cycle_day  # 0-7
                forced_load = None
                for load in self.forced_appliance_loads:
                    if load.get('appliance') == 'washer' and load['day'] == day_of_cycle and load['hour'] == self.hour_of_day:
                        forced_load = load
                        break
                
                if forced_load:
                    # Load washer at forced time
                    if self.in_replay:
                        # Record for replay verification
                        if hasattr(self, 'replay_actual_events'):
                            self.replay_actual_events['washer_loads'].append({
                                'appliance': 'washer', 'day': day_of_cycle, 'hour': self.hour_of_day
                            })
                    self.washer_loaded = True
                    self.washer_hours_loaded = 0.0
                    self.washer_load_price = self.electricity_prices[self.hour_of_day]
                    self.washer_started_before_peak = False
                    self.washer_scheduled_delay = 0
                    self.washer_delay_set_this_step = False
                    self.washer_load_hour = self.hour_of_day
                    if not self.washer_loaded_today:
                        if not getattr(self, 'in_replay', False):
                            self.total_washer_loads += 1
                        washer_load_generated = True
                    self.washer_loaded_today = True
                # IMPORTANT: Do NOT run random generation code when in forced mode
            elif not getattr(self, 'in_replay', False):
                # Normal random mode - only run when NOT in forced mode and NOT in replay
                washer_prob = 0.0
                
                if self.day_of_week < 5:  # Weekday (0-4 = Mon-Fri)
                    if 17 <= self.hour_of_day < 22:  # 5pm-10pm
                        washer_prob = 0.10  # Reduced from 0.20
                else:  # Weekend (5-6 = Sat-Sun)
                    if 9 <= self.hour_of_day < 22:  # 9am-10pm
                        washer_prob = 0.12  # Reduced from 0.25
                
                # Only apply previous day adjustment if we're in the correct time window
                if washer_prob > 0:
                    # Previous day washer adjustment
                    if self.washer_cycle_completed_yesterday:
                        # Washer cycle completed yesterday: decrease probability to 10%
                        washer_prob = 0.10
                    else:
                        # No washer cycle yesterday: increase probability by 10%
                        washer_prob *= 1.10
                
                if np.random.random() < washer_prob:
                    self.washer_loaded = True
                    self.washer_hours_loaded = 0.0
                    self.washer_load_price = self.electricity_prices[self.hour_of_day]
                    self.washer_started_before_peak = False
                    self.washer_scheduled_delay = 0  # Reset scheduled delay
                    self.washer_delay_set_this_step = False  # Reset flag - ready for new delay
                    # Store load time for deadline checking
                    self.washer_load_hour = self.hour_of_day
                    # Increment total washer loads generated (only once per day)
                    if not self.washer_loaded_today:
                        self.total_washer_loads += 1
                        washer_load_generated = True  # Track that a load was generated
                    # Track that washer was loaded today
                    self.washer_loaded_today = True
                    
                    # Record this event for repeat workaround
                    day_of_cycle = self.ppo_cycle_day
                    self.record_appliance_load_event('washer', day_of_cycle, self.hour_of_day)
        
        # DISHWASHER: 30% between 8pm-11pm any day, 25% between 1pm-4pm on weekends
        # Deadline: If loaded 1-4pm on weekends, must start before 7pm
        #           If loaded 8pm-11pm, must start before 6am
        # Cannot load if in cooldown period (3 hours after completion)
        if not self.vacation_mode and not self.dishwasher_loaded_today and not self.dishwasher_loaded and not self.dishwasher_running and self.dishwasher_cooldown_hours <= 0:
            # Check if we should load at forced hour (for repeat workaround)
            if self.forced_appliance_loads:
                # Check if there's a forced dishwasher load at this day/hour
                day_of_cycle = self.ppo_cycle_day  # 0-7
                forced_load = None
                for load in self.forced_appliance_loads:
                    if load.get('appliance') == 'dishwasher' and load['day'] == day_of_cycle and load['hour'] == self.hour_of_day:
                        forced_load = load
                        break
                
                if forced_load:
                    # Load dishwasher at forced time
                    if self.in_replay:
                        # Record for replay verification
                        if hasattr(self, 'replay_actual_events'):
                            self.replay_actual_events['dishwasher_loads'].append({
                                'appliance': 'dishwasher', 'day': day_of_cycle, 'hour': self.hour_of_day
                            })
                    self.dishwasher_loaded = True
                    self.dishwasher_hours_loaded = 0.0
                    self.dishwasher_load_price = self.electricity_prices[self.hour_of_day]
                    self.dishwasher_started_before_peak = False
                    self.dishwasher_scheduled_delay = 0
                    self.dishwasher_delay_set_this_step = False
                    self.dishwasher_load_hour = self.hour_of_day
                    if not self.dishwasher_loaded_today:
                        if not getattr(self, 'in_replay', False):
                            self.total_dishwasher_loads += 1
                        dishwasher_load_generated = True
                    self.dishwasher_loaded_today = True
                # IMPORTANT: Do NOT run random generation code when in forced mode
            elif not getattr(self, 'in_replay', False):
                # Normal random mode - only run when NOT in forced mode and NOT in replay
                dishwasher_prob = 0.0
                
                # Evening: 8pm-11pm any day
                if 20 <= self.hour_of_day < 23:  # 8pm-11pm
                    dishwasher_prob = 0.15  # Reduced from 0.30
                
                # Afternoon on weekends: 1pm-4pm
                if self.day_of_week >= 5 and 13 <= self.hour_of_day < 16:  # 1pm-4pm on weekends
                    dishwasher_prob = 0.12  # Reduced from 0.25
                
                # Previous day dishwasher adjustment
                if self.dishwasher_cycle_completed_yesterday:
                    # Dishwasher cycle completed yesterday: decrease probability by 5%
                    dishwasher_prob *= 0.95
                else:
                    # No dishwasher cycle yesterday: increase probability by 15%
                    dishwasher_prob *= 1.15
                
                if np.random.random() < dishwasher_prob:
                    self.dishwasher_loaded = True
                    self.dishwasher_hours_loaded = 0.0
                    self.dishwasher_load_price = self.electricity_prices[self.hour_of_day]
                    self.dishwasher_started_before_peak = False
                    self.dishwasher_scheduled_delay = 0  # Reset scheduled delay
                    self.dishwasher_delay_set_this_step = False  # Reset flag - ready for new delay
                    # Store load time for deadline checking
                    self.dishwasher_load_hour = self.hour_of_day
                    # Increment total dishwasher loads generated (only once per day)
                    if not self.dishwasher_loaded_today:
                        self.total_dishwasher_loads += 1
                        dishwasher_load_generated = True  # Track that a load was generated
                    # Track that dishwasher was loaded today
                    self.dishwasher_loaded_today = True
                    
                    # Record this event for repeat workaround
                    day_of_cycle = self.ppo_cycle_day
                    self.record_appliance_load_event('dishwasher', day_of_cycle, self.hour_of_day)
                
        return shower_events, appliance_events, washer_load_generated, dishwasher_load_generated
    
    def _get_start_hour_score(self, appliance_type: str, hour: int) -> float:
        """
        Score a start hour for an appliance.
        
        Preferred windows:
          - Dishwasher best: 0-1 AM (+8)
          - Washer best: 22-23h (+6)
          - Good off-peak: 1-3h, 20-22h (+3)
          - OK morning: 5-8h (+1)
          - Neutral daytime: 8-15h (0)
          - Avoid deep sleep: 3-5h (-6)
          - Avoid peak electricity: 15-20h (-8)
        
        Args:
            appliance_type: 'washer' or 'dishwasher'
            hour: Hour of day (0-23)
        
        Returns:
            Score value
        """
        # Best dishwasher window: midnight to 2 AM
        if 0 <= hour <= 1:
            if appliance_type == 'dishwasher':
                return 8.0
            else:
                return 4.0
        
        # Good off-peak: 1-3 AM
        if 1 < hour < 3:
            return 3.0
        
        # Avoid deep sleep: 3-5 AM
        if 3 <= hour < 5:
            return -6.0
        
        # OK morning: 5-8 AM
        if 5 <= hour < 8:
            return 1.0
        
        # Neutral daytime: 8 AM - 3 PM
        if 8 <= hour < 15:
            return 0.0
        
        # Avoid peak electricity: 3-8 PM
        if 15 <= hour < 20:
            return -8.0
        
        # Good evening: 8-10 PM
        if 20 <= hour < 22:
            return 3.0
        
        # Best washer window: 10 PM - midnight
        if 22 <= hour <= 23:
            if appliance_type == 'washer':
                return 6.0
            else:
                return 3.0
        
        return 0.0

    def _calculate_delay_quality_reward(self, appliance_type: str, delay_hours: int,
                                        current_hour: int, electricity_price: float,
                                        top_temp: float, optimal_temp: float,
                                        ambient_temp: float, hours_loaded: float, heating_action: int = 0) -> float:
        """
        Reward for choosing appropriate delay based on current conditions.
        
        Design:
          - Max delay: 7 hours (deadline penalty applies for >= 4h)
          - Avoid starts during 3-8 PM (peak) and 3-5 AM (deep sleep)
          - Reward starts during off-peak windows
          - Temperature readiness matters for immediate starts
        
        Args:
            appliance_type: 'washer' or 'dishwasher'
            delay_hours: Delay in hours (0 to 7, where 0 = immediate start)
            current_hour: Current hour of day (0-23)
            electricity_price: Current electricity price ($/kWh)
            top_temp: Top tank temperature (°C)
            optimal_temp: Optimal temperature for appliance (°C)
            ambient_temp: Ambient temperature (°C)
            hours_loaded: Hours since appliance was loaded
            heating_action: Current heating level (0-4)
        
        Returns:
            Reward value
        """
        reward = 0.0
        
        # Calculate predicted start hour
        if delay_hours == 0:
            start_hour = current_hour
        else:
            start_hour = (current_hour + delay_hours) % 24
        
        # --- DEADLINE PENALTY (soft limit: frozen delay >= 4 hours) ---
        if delay_hours >= 4:
            # Penalty starts at 4 hours with power 1.5
            overshoot = delay_hours - 4
            reward -= 5.0 + (overshoot ** 1.5) * 10.0
            return reward  # No other rewards matter if deadline exceeded
        
        # --- IMMEDIATE START (delay == 0) ---
        if delay_hours == 0:
            # Temperature readiness (quadratic, clamped)
            temp_readiness = min(1.0, top_temp / optimal_temp) if optimal_temp > 0 else 0.0
            
            if temp_readiness >= 1.0:
                reward += 10.0 * temp_readiness**2
            else:
                reward -= 10.0 * (1.0 / max(0.1, temp_readiness))**2
            
            reward = max(-40.0, min(40.0, reward))
            
            # Time slot score for current hour
            reward += self._get_start_hour_score(appliance_type, current_hour)
        
        # --- DELAYED START (delay > 0) ---
        else:
            # Time slot score for predicted start hour
            reward += self._get_start_hour_score(appliance_type, start_hour)
            
            # Bonus if delay moves from bad slot to good slot
            current_score = self._get_start_hour_score(appliance_type, current_hour)
            future_score = self._get_start_hour_score(appliance_type, start_hour)
            if future_score > current_score:
                reward += 3.0  # Smart delay bonus
        
        # --- PEAK AVOIDANCE REWARD ---
        # Applies when load transition is between 9 AM and 8 PM (hours 9-20).
        # Any load in this window could start during peak (16-20) depending on delay.
        # Peak hours: 16, 17, 18, 19, 20. Hour 21 (9 PM) is off-peak.
        if 9 <= current_hour <= 20:
            if start_hour >= 21 or start_hour < 16:
                reward += 8.0   # Starts outside peak — good
            else:
                reward -= 8.0   # Starts during peak — bad
        
        return reward
    
    def _calculate_timing_window_bonus(self, appliance_type: str, start_hour: int) -> float:
        """
        One-time bonus/penalty when an appliance actually starts running.
        Uses the unified time slot scoring plus temperature readiness.
        
        Args:
            appliance_type: 'washer' or 'dishwasher'
            start_hour: Hour when appliance actually started (0-23)
        
        Returns:
            Bonus value
        """
        # Use the unified time slot scoring
        return self._get_start_hour_score(appliance_type, start_hour)
    
    def _calculate_temp_preparation_reward(self, appliance_loaded: bool, delay_hours: int,
                                          top_temp: float, optimal_temp: float,
                                          ambient_temp: float) -> float:
        """
        Reward for maintaining/building temperature when appliance will start soon.
        Urgency scales with how soon the appliance will start (max 6h delay).
        
        Args:
            appliance_loaded: Whether appliance is loaded
            delay_hours: Hours until scheduled start
            top_temp: Top tank temperature (°C)
            optimal_temp: Optimal temperature for appliance (°C)
            ambient_temp: Ambient temperature (°C)
        
        Returns:
            Reward value (0 to +5)
        """
        if not appliance_loaded:
            return 0.0
        
        # Urgency based on delay (tighter with 6h max)
        if delay_hours == 0:
            urgency = 1.0
        elif delay_hours <= 2:
            urgency = 0.8
        elif delay_hours <= 4:
            urgency = 0.5
        else:
            urgency = 0.2
        
        # Temperature readiness (normalized)
        temp_advantage = max(0, top_temp - ambient_temp)
        temp_to_optimal = max(0.1, optimal_temp - ambient_temp)
        normalized_temp = min(1.0, temp_advantage / temp_to_optimal)
        
        reward = normalized_temp * urgency * 5.0
        
        return reward
    
    def _calculate_deadline_penalty(self, hours_loaded: float, delay_hours: int) -> float:
        """
        Penalize frozen delays >= 4 hours.
        
        Only uses the frozen delay value (captured at load transition).
        Penalty starts at 4 hours, increases with power 1.5.
        
        Args:
            hours_loaded: (unused, kept for API compatibility)
            delay_hours: Frozen delay hours (0-7)
        
        Returns:
            Penalty value (-57 to 0)
        """
        if delay_hours >= 4:
            overshoot = delay_hours - 4
            return -(5.0 + (overshoot ** 1.5) * 10.0)
        
        return 0.0
        
    def _calculate_reward(self, actions: Dict, shower_events: List, appliance_events: List) -> Tuple[float, Dict]:
        """Calculate comprehensive reward based on multiple factors"""
        reward_components = {}
        
        # Extract action components
        heating_action = actions['heating']
        washer_delay_hours = actions['washer_delay']
        dishwasher_delay_hours = actions['dishwasher_delay']
        
        # Calculate derived temperatures
        avg_temp = np.mean(self.layer_temps)
        top_temp = np.mean(self.layer_temps[-2:])
        
        # 1. Energy cost component
        # Note: self.dt=0.1 is for thermal substeps, but each step() is 1 full hour
        # So energy calculation uses 1.0 hour, not self.dt
        power_levels = [0, 1000, 2000, 3000, 4000]  # Watts (matches thermal dynamics)
        energy_used = power_levels[heating_action] / 1000.0  # kWh per hour (1 hour per step)
        electricity_price = self.electricity_prices[self.hour_of_day]
        energy_cost = energy_used * electricity_price
        if not getattr(self, 'in_replay', False):
            self.total_energy_cost += energy_cost
            self.daily_cost_accumulator += energy_cost
        
        reward_components['energy'] = -energy_cost
        
        # 2. Comfort component (showers) - ENHANCED: Quadratic penalty for cold, increased reward for hot
        comfort_reward = 0.0
        
        # Check if there are multiple simultaneous showers (2 or more)
        num_showers = len(shower_events)
        if num_showers >= 2:
            shower_multiplier = 0.4
        elif self.dishwasher_loaded and self.washer_loaded:
            shower_multiplier = 0.4  # Both appliances loaded
        elif self.washer_loaded or self.dishwasher_loaded:
            shower_multiplier = 0.15  # One appliance loaded
        else:
            shower_multiplier = 0.1  # No appliances loaded
        
        for event in shower_events:
            temp_diff = event['actual_temp'] - event['desired_temp']  + 2 # Signed difference
            
            if temp_diff >= 0:  # Water is at or above desired temperature
                comfort_reward += 10.0 * shower_multiplier  
            else:  # Water is below desired temperature (COLD SHOWER)
                # QUADRATIC PENALTY for cold showers (much stronger penalty)
                # 2x penalty if we're in repeat mode due to shower
                penalty_multiplier = 2.0 if getattr(self, 'in_repeat_due_to_shower', False) else 1.0
                
                # Quadratic penalty: -|temp_diff|^2 * shower_multiplier * penalty_multiplier
                comfort_reward -= (abs(temp_diff) ** 2) * shower_multiplier * penalty_multiplier
                if not getattr(self, 'in_replay', False):
                    self.comfort_violations += 1
                
        reward_components['comfort'] = comfort_reward
        
        # 3. Appliance rewards - NEW DELAY-BASED SYSTEM
        appliance_reward = 0.0
        
        # Get current price
        current_price = self.electricity_prices[self.hour_of_day]
        
        # Washer rewards
        if self.washer_loaded:
            # Delay quality reward (use frozen delay, not current action)
            appliance_reward += self._calculate_delay_quality_reward(
                'washer', self.washer_frozen_delay, self.hour_of_day,
                current_price, top_temp, 
                self.appliances['washer']['optimal_temp'],
                self.ambient_temp, self.washer_hours_loaded, heating_action
            )
            
            # Temperature preparation reward (use frozen delay)
            appliance_reward += self._calculate_temp_preparation_reward(
                True, self.washer_frozen_delay, top_temp,
                self.appliances['washer']['optimal_temp'],
                self.ambient_temp
            )
            
            # Deadline penalty (use frozen delay)
            appliance_reward += self._calculate_deadline_penalty(
                self.washer_hours_loaded, self.washer_frozen_delay
            )
        
        # Check if washer started this step (for timing window bonus)
        washer_started = (
            self.washer_running and 
            self.washer_time_remaining == self.appliances['washer']['cycle_duration']
        )
        
        if washer_started:
            # Timing window bonus (if starting this step)
            appliance_reward += self._calculate_timing_window_bonus(
                'washer', self.hour_of_day
            )
            # Track washer start for ordering metric
            self.washer_started_today = True
            self.washer_start_hour_today = self.hour_of_day
        
        # Dishwasher rewards
        if self.dishwasher_loaded:
            # Delay quality reward (use frozen delay, not current action)
            appliance_reward += self._calculate_delay_quality_reward(
                'dishwasher', self.dishwasher_frozen_delay, self.hour_of_day,
                current_price, top_temp,
                self.appliances['dishwasher']['optimal_temp'],
                self.ambient_temp, self.dishwasher_hours_loaded, heating_action
            )
            
            # Temperature preparation reward (use frozen delay)
            appliance_reward += self._calculate_temp_preparation_reward(
                True, self.dishwasher_frozen_delay, top_temp,
                self.appliances['dishwasher']['optimal_temp'],
                self.ambient_temp
            )
            
            # Deadline penalty (use frozen delay)
            appliance_reward += self._calculate_deadline_penalty(
                self.dishwasher_hours_loaded, self.dishwasher_frozen_delay
            )
        
        # Check if dishwasher started this step (for timing window bonus)
        dishwasher_started = (
            self.dishwasher_running and 
            self.dishwasher_time_remaining == self.appliances['dishwasher']['cycle_duration']
        )
        
        if dishwasher_started:
            # Timing window bonus (if starting this step)
            appliance_reward += self._calculate_timing_window_bonus(
                'dishwasher', self.hour_of_day
            )
            # Track dishwasher start for ordering metric
            self.dishwasher_started_today = True
            self.dishwasher_start_hour_today = self.hour_of_day
        
        # NEW: Penalty for cold appliance starts when other appliance is loaded
        # When one appliance starts with cold water while the other is loaded,
        # apply 10x multiplier to the existing cold start penalty
        top_temp = np.mean(self.layer_temps[-2:])
        cold_temp_threshold = 56.0  
        
        # Washer starting with cold water while dishwasher is loaded
        if washer_started and self.dishwasher_loaded and top_temp < cold_temp_threshold:
            # Calculate cold start penalty (quadratic based on temperature deficit)
            temp_deficit = cold_temp_threshold - top_temp
            cold_penalty = -(temp_deficit ** 2)  # Quadratic penalty 
            appliance_reward += cold_penalty * 0.2  # Reduced from 0.4
        
        # Dishwasher starting with cold water while washer is loaded
        if dishwasher_started and self.washer_loaded and top_temp < (cold_temp_threshold):
            # Calculate cold start penalty (quadratic based on temperature deficit)
            temp_deficit = cold_temp_threshold - top_temp
            cold_penalty = -(temp_deficit ** 2)  # Quadratic penalty
            appliance_reward += cold_penalty * 0.2  # Reduced from 0.4
        
        # Both appliances loaded penalty
        if self.dishwasher_loaded and self.washer_loaded and top_temp < cold_temp_threshold:
            # Calculate cold start penalty (quadratic based on temperature deficit)
            temp_deficit = cold_temp_threshold - top_temp
            cold_penalty = -(temp_deficit ** 2)  # Quadratic penalty
            appliance_reward += cold_penalty * 0.15  # Reduced from 0.3
        
        # APPLIANCE STAGGERING: Reward spreading starts across different hours
        
        # Signal 1: At delay decision time — if both loaded, compare predicted start hours
        if self.washer_loaded and self.dishwasher_loaded and not self.washer_running and not self.dishwasher_running:
            # Calculate predicted start hours for each (use frozen delays)
            if self.washer_frozen_delay == 0:
                washer_predicted_start = self.hour_of_day
            else:
                washer_predicted_start = (self.hour_of_day + self.washer_frozen_delay) % 24
            
            if self.dishwasher_frozen_delay == 0:
                dishwasher_predicted_start = self.hour_of_day
            else:
                dishwasher_predicted_start = (self.hour_of_day + self.dishwasher_frozen_delay) % 24
            
            # Calculate circular hour gap (0-12 range, wrapping around midnight)
            hour_gap = abs(washer_predicted_start - dishwasher_predicted_start)
            hour_gap = min(hour_gap, 24 - hour_gap)  # Circular distance
            
            if hour_gap >= 3:
                appliance_reward += 5.0   # Well staggered
            elif hour_gap >= 2:
                appliance_reward += 3.0   # Reasonably staggered
            elif hour_gap >= 1:
                appliance_reward += 0.0   # Adjacent hours — neutral
            else:
                appliance_reward -= 5.0   # Same hour — penalize
            
            # Bonus if washer starts before dishwasher (accounting for 24-hour boundary)
            # Calculate forward distance from washer to dishwasher
            forward_distance = (dishwasher_predicted_start - washer_predicted_start) % 24
            if forward_distance > 0 and forward_distance <= 12:
                # Washer starts before dishwasher (within 12 hours forward)
                appliance_reward += 4.0  # Washer starts first (preferred order)
            elif forward_distance > 12:
                # Washer starts after dishwasher (dishwasher is ahead)
                appliance_reward -= 4.0  # Washer starts after dishwasher (penalize)
        
        # Signal 2: At actual start time — penalize if both running simultaneously
        # Also track simultaneous start for metrics
        if washer_started and self.dishwasher_running:
            appliance_reward -= 8.0  # Washer started while dishwasher already running
            self.simultaneous_start_today = True  # Mark simultaneous start
        if dishwasher_started and self.washer_running:
            appliance_reward -= 8.0  # Dishwasher started while washer already running
            self.simultaneous_start_today = True  # Mark simultaneous start
        
        # Signal 3: Both started this step (neither was running before)
        if washer_started and dishwasher_started:
            self.simultaneous_start_today = True  # Mark simultaneous start
                
        reward_components['appliances'] = appliance_reward
        
        # 4. Temperature efficiency - DAYTIME vs NIGHTTIME
        # Daytime: midnight to 3 AM, 6 AM to midnight (maintain 54-64°C)
        # Nighttime: 3 AM to 6 AM (maintain 43-53°C, which is 11°C less than daytime)
        efficiency_reward = 0.0
        
        is_daytime = (0 <= self.hour_of_day < 3) or (6 <= self.hour_of_day < 24)
        is_nighttime = 3 <= self.hour_of_day < 6
        
        # LARGE PENALTY for temperatures exceeding 62°C (safety/efficiency)
        if avg_temp > 64:
            excess_temp = avg_temp - 64
            efficiency_reward -= (excess_temp ** 1.5)
        if is_daytime:
            # DAYTIME (midnight-3 AM, 6 AM-midnight): Maintain optimal temperature
            # Goal: 58°C
            temp_goal = 58
            efficiency_reward += 20 - abs(avg_temp - temp_goal)
        elif is_nighttime:
            # NIGHTTIME (3 AM to 6 AM): Lower goal temperature
            # Goal: 50°C (10°C lower than daytime)
            temp_goal = 50
            efficiency_reward += 20 - abs(avg_temp - temp_goal)
            
        reward_components['efficiency'] = efficiency_reward
        
        # 5. Smart scheduling bonus - ENHANCED with specific appliance time windows
        scheduling_bonus = 0.0
        
        # Off-peak heating bonus (price <= $0.30/kWh) - positive, scale x1
        if electricity_price <= 0.30:
            scheduling_bonus += heating_action * 2.0
        else:
            scheduling_bonus += 10.0 - 5.0 * heating_action
        
        # Note: Appliance-specific scheduling bonuses are now handled in timing_window_bonus
        # which is called when appliances actually start
        
        # Vacation mode efficiency - positive, scale x1
        if self.vacation_mode:
            if heating_action == 0:
                scheduling_bonus += 0.5  # Reduced from 1.0
            elif 2 <= self.hours_until_return <= 6 and heating_action > 0:
                scheduling_bonus += 1.0  # Reduced from 2.0 (Smart pre-heating)
        
        # Early morning heating bonus - encourage smart heating schedule
        # 2-4 AM: Reward for NOT heating (deep sleep hours, minimize disturbance)
        if 2 <= self.hour_of_day <= 4 and heating_action == 0 and np.mean(self.layer_temps[-2:]) > 44:
            scheduling_bonus += 5.0
        
        # 5-8 AM: Reward for heating (early morning preparation, off-peak hours)
        if 5 <= self.hour_of_day <= 8 and heating_action > 0:
            # Base bonus reduced to 2.5
            scheduling_bonus += 2.5  # Reduced from 5.0
            
            # Additional bonus: proportional to number of "previous day activity" inputs with 0 value
            # Count how many people didn't shower yesterday (0 values in first 4 inputs)
            # Plus washer and dishwasher not loaded yesterday (0 values in last 2 inputs)
            # This encourages heating when household is less active (more likely to need hot water)
            prev_day_inactivity_count = 0
            
            # Count people who didn't shower yesterday (shower_taken_yesterday == False)
            for person_id in range(self.num_people):
                if not self.people_state[person_id].get('shower_taken_yesterday', False):
                    prev_day_inactivity_count += 0.5
            
            # Count appliances not loaded yesterday
            if not self.washer_loaded_yesterday:
                prev_day_inactivity_count += 1
            if not self.dishwasher_loaded_yesterday:
                prev_day_inactivity_count += 1
            
            # Bonus proportional to inactivity count and heating level
            # Max 6 inactivity points, heating_action ranges 1-4
            # Max bonus: 6 * 4 * 0.1 = 2.4 (reduced from 0.3)
            inactivity_bonus = prev_day_inactivity_count * heating_action * 0.1  # Reduced from 0.3
            scheduling_bonus += inactivity_bonus
        
        # Appliance activity bonuses (encourage starting appliances when previous day was inactive)
        # These bonuses are applied when appliances actually start (detected by checking if they just started running)
        
        # Check if washer just started (running and at full cycle duration)
        washer_just_started = (
            self.washer_running and 
            self.washer_time_remaining == self.appliances['washer']['cycle_duration']
        )
        
        # Check if dishwasher just started (running and at full cycle duration)
        dishwasher_just_started = (
            self.dishwasher_running and 
            self.dishwasher_time_remaining == self.appliances['dishwasher']['cycle_duration']
        )
        
        # Dishwasher bonus: reward for starting when dishwasher wasn't loaded yesterday
        if dishwasher_just_started and not self.dishwasher_loaded_yesterday:
            scheduling_bonus += 1.0  # Reduced from 2.0
        
        # Washer bonus: strong reward for starting when washer wasn't loaded yesterday
        if washer_just_started and not self.washer_loaded_yesterday:
            scheduling_bonus += 1.5  # Reduced from 3.0
                
        reward_components['scheduling'] = scheduling_bonus
        
        # 6.5. APPLIANCE MIXING EFFICIENCY PENALTY - Quadratic penalty for temperature difference
        # Only applied when NOT in vacation mode
        # Penalizes when top temperature is far from 62°C (appliance optimal temp)
        # Also proportional to cold water input temperature difference
        mixing_efficiency_penalty = 0.0
        
        if not self.vacation_mode:
            top_temp = np.mean(self.layer_temps[-2:])
            target_temp = 62.0  # Appliance optimal temperature
            cold_water_temp = self.inlet_water_temp
            
            # Calculate temperature difference from target (54°C)
            temp_diff_from_target = abs(top_temp - target_temp)
            
            # Calculate cold water temperature factor (how far cold water is from target)
            # This represents the "mixing range" available
            cold_water_factor = max(0.1, target_temp - cold_water_temp)  # Min 0.1 to avoid division issues
            
            # Quadratic penalty: proportional to (temp_diff)^2 * cold_water_factor
            # This encourages maintaining 54°C when cold water is far from target
            mixing_efficiency_penalty = -(temp_diff_from_target) * ((cold_water_factor / 20.0) ** 1.5) * 0.1
            # Divide by 20 to normalize (typical cold_water_factor is 40-50)
            # Apply 1.5 power for non-linear scaling
            # Multiply by 0.1 to keep penalty reasonable
        
        reward_components['mixing_efficiency'] = mixing_efficiency_penalty
        
        # 7. VACATION EFFICIENCY PENALTY - Penalize heating during vacation (except 6h before return)
        # CRITICAL: Vacation reward logic - simplified and more direct
        vacation_reward = 0.0
        
        if self.vacation_mode:
            # Check if we're in preheating period (last 10 hours before return)
            allow_preheating = (self.vacation_mode and 
                              self.hours_until_return > 0 and 
                              self.hours_until_return <= 6)
            
            if not allow_preheating:
                # REST OF VACATION: No rewards or penalties
                # The model should learn to not heat through other reward signals
                # We don't penalize or reward anything here
                vacation_reward = 0.0
            else:
                # PREHEATING PERIOD (0 < hours_until_return <= 10):
                # Reward based on temperature difference from target (54°C)
                # Reward = 100 - (54 - top_temp)^1.5
                # This incentivizes reaching 54°C regardless of heating action
                top_temp = np.mean(self.layer_temps[-2:])  # Top 2 layers
                temp_diff = max(0.0, 54.0 - top_temp)  # Only penalize if below target
                vacation_reward = 50.0 - (temp_diff ** 1.5)  # Penalty for temperature difference
        
        reward_components['vacation'] = vacation_reward
        
        # Calculate total reward with weights
        # CRITICAL: During vacation, vacation reward must DOMINATE all other rewards
        total_reward = (
            20.0 * reward_components['energy'] +
            2.0 * reward_components['comfort'] +
            1.0 * reward_components['efficiency'] +
            0.5 * reward_components['appliances'] +
            0.5 * reward_components['scheduling'] +
            1.0 * reward_components['mixing_efficiency'] +
            2.0 * reward_components['vacation']
        )
        
        reward_components['total'] = total_reward
        
        return total_reward, reward_components
        
    def save_ppo_snapshot(self):
        """Save environment state at start of PPO cycle for replay.
        Also captures all event timings (showers, appliance loads) for deterministic replay."""
        import torch
        self.ppo_snapshot = {
            'current_step': self.current_step,
            'layer_temps': self.layer_temps.copy(),
            'np_random_state': np.random.get_state(),
            'py_random_state': random.getstate(),
            'torch_random_state': torch.random.get_rng_state(),
            'shower_taken_yesterday': {pid: self.people_state[pid].get('shower_taken_yesterday', False) for pid in range(self.num_people)},
            'washer_loaded_yesterday': self.washer_loaded_yesterday if hasattr(self, 'washer_loaded_yesterday') else False,
            'dishwasher_loaded_yesterday': self.dishwasher_loaded_yesterday if hasattr(self, 'dishwasher_loaded_yesterday') else False,
            'washer_loaded': self.washer_loaded,
            'washer_running': self.washer_running,
            'washer_hours_loaded': self.washer_hours_loaded,
            'washer_time_remaining': self.washer_time_remaining,
            'washer_scheduled_delay': self.washer_scheduled_delay,
            'washer_delay_set_this_step': self.washer_delay_set_this_step,
            'washer_frozen_delay': self.washer_frozen_delay,
            'washer_cooldown_hours': self.washer_cooldown_hours,
            'washer_cycle_completed_yesterday': self.washer_cycle_completed_yesterday,
            'washer_load_price': self.washer_load_price if hasattr(self, 'washer_load_price') else None,
            'washer_load_hour': self.washer_load_hour if hasattr(self, 'washer_load_hour') else None,
            'washer_started_before_peak': self.washer_started_before_peak if hasattr(self, 'washer_started_before_peak') else False,
            'dishwasher_loaded': self.dishwasher_loaded,
            'dishwasher_running': self.dishwasher_running,
            'dishwasher_hours_loaded': self.dishwasher_hours_loaded,
            'dishwasher_time_remaining': self.dishwasher_time_remaining,
            'dishwasher_scheduled_delay': self.dishwasher_scheduled_delay,
            'dishwasher_delay_set_this_step': self.dishwasher_delay_set_this_step,
            'dishwasher_frozen_delay': self.dishwasher_frozen_delay,
            'dishwasher_cooldown_hours': self.dishwasher_cooldown_hours,
            'dishwasher_cycle_completed_yesterday': self.dishwasher_cycle_completed_yesterday,
            'dishwasher_load_price': self.dishwasher_load_price if hasattr(self, 'dishwasher_load_price') else None,
            'dishwasher_load_hour': self.dishwasher_load_hour if hasattr(self, 'dishwasher_load_hour') else None,
            'dishwasher_started_before_peak': self.dishwasher_started_before_peak if hasattr(self, 'dishwasher_started_before_peak') else False,
            'people_state': {pid: dict(self.people_state[pid]) for pid in range(self.num_people)},
            'washer_loaded_today': self.washer_loaded_today,
            'dishwasher_loaded_today': self.dishwasher_loaded_today,
            'simultaneous_start_today': self.simultaneous_start_today,
            'washer_started_today': self.washer_started_today,
            'dishwasher_started_today': self.dishwasher_started_today,
            'washer_start_hour_today': self.washer_start_hour_today,
            'dishwasher_start_hour_today': self.dishwasher_start_hour_today,
            'prev_washer_loaded': self.prev_washer_loaded,
            'prev_dishwasher_loaded': self.prev_dishwasher_loaded,
            'hour_of_day': self.hour_of_day,
            'day_of_week': self.day_of_week,
            'ppo_cycle_day': self.ppo_cycle_day if hasattr(self, 'ppo_cycle_day') else 0,
            'day_of_year': self.day_of_year,
            'year': self.year,
            'ambient_temp': self.ambient_temp,
            'inlet_water_temp': self.inlet_water_temp,
            'daily_avg_temp': self.daily_avg_temp,
            'vacation_mode': self.vacation_mode,
            'vacation_type': self.vacation_type,
            'hours_until_return': self.hours_until_return,
            'vacation_just_started': self.vacation_just_started,
            'vacation_just_ended': self.vacation_just_ended,
            '_prev_vacation_mode': self._prev_vacation_mode,
            'deferred_showers': dict(self.deferred_showers) if hasattr(self, 'deferred_showers') else {},
            # Temperature model internal state (critical for deterministic replay)
            'temp_model_current_day': self.temp_model.current_day,
            'temp_model_daily_avg_temp': self.temp_model.daily_avg_temp,
        }

    def restore_ppo_snapshot(self):
        """Restore environment state from saved PPO snapshot for replay."""
        if self.ppo_snapshot is None:
            return False
        s = self.ppo_snapshot
        self.current_step = s['current_step']
        self.layer_temps = s['layer_temps'].copy()
        np.random.set_state(s['np_random_state'])
        random.setstate(s['py_random_state'])
        
        for pid in range(self.num_people):
            self.people_state[pid] = dict(s['people_state'][pid])
            if 'shower_taken_yesterday' in s:
                self.people_state[pid]['shower_taken_yesterday'] = s['shower_taken_yesterday'].get(pid, False)
        self.washer_loaded_yesterday = s['washer_loaded_yesterday']
        self.dishwasher_loaded_yesterday = s['dishwasher_loaded_yesterday']
        self.washer_loaded = s['washer_loaded']
        self.washer_running = s['washer_running']
        self.washer_hours_loaded = s['washer_hours_loaded']
        self.washer_time_remaining = s['washer_time_remaining']
        self.washer_scheduled_delay = s['washer_scheduled_delay']
        self.washer_delay_set_this_step = s['washer_delay_set_this_step']
        self.washer_frozen_delay = s['washer_frozen_delay']
        self.washer_cooldown_hours = s['washer_cooldown_hours']
        self.washer_cycle_completed_yesterday = s['washer_cycle_completed_yesterday']
        self.washer_load_price = s.get('washer_load_price', None)
        self.washer_load_hour = s.get('washer_load_hour', None)
        self.washer_started_before_peak = s.get('washer_started_before_peak', False)
        self.dishwasher_loaded = s['dishwasher_loaded']
        self.dishwasher_running = s['dishwasher_running']
        self.dishwasher_hours_loaded = s['dishwasher_hours_loaded']
        self.dishwasher_time_remaining = s['dishwasher_time_remaining']
        self.dishwasher_scheduled_delay = s['dishwasher_scheduled_delay']
        self.dishwasher_delay_set_this_step = s['dishwasher_delay_set_this_step']
        self.dishwasher_frozen_delay = s['dishwasher_frozen_delay']
        self.dishwasher_cooldown_hours = s['dishwasher_cooldown_hours']
        self.dishwasher_cycle_completed_yesterday = s['dishwasher_cycle_completed_yesterday']
        self.dishwasher_load_price = s.get('dishwasher_load_price', None)
        self.dishwasher_load_hour = s.get('dishwasher_load_hour', None)
        self.dishwasher_started_before_peak = s.get('dishwasher_started_before_peak', False)
        self.washer_loaded_today = s['washer_loaded_today']
        self.dishwasher_loaded_today = s['dishwasher_loaded_today']
        self.simultaneous_start_today = s['simultaneous_start_today']
        self.washer_started_today = s['washer_started_today']
        self.dishwasher_started_today = s['dishwasher_started_today']
        self.washer_start_hour_today = s['washer_start_hour_today']
        self.dishwasher_start_hour_today = s['dishwasher_start_hour_today']
        self.prev_washer_loaded = s['prev_washer_loaded']
        self.prev_dishwasher_loaded = s['prev_dishwasher_loaded']
        self.hour_of_day = s['hour_of_day']
        self.day_of_week = s['day_of_week']
        self.ppo_cycle_day = s.get('ppo_cycle_day', 0)
        self.day_of_year = s['day_of_year']
        self.year = s['year']
        self.ambient_temp = s['ambient_temp']
        self.inlet_water_temp = s['inlet_water_temp']
        self.daily_avg_temp = s['daily_avg_temp']
        self.vacation_mode = s['vacation_mode']
        self.vacation_type = s['vacation_type']
        self.hours_until_return = s['hours_until_return']
        self.vacation_just_started = s['vacation_just_started']
        self.vacation_just_ended = s['vacation_just_ended']
        self._prev_vacation_mode = s['_prev_vacation_mode']
        
        # Restore deferred showers queue
        if 'deferred_showers' in s:
            self.deferred_showers = defaultdict(list, s['deferred_showers'])
        else:
            self.deferred_showers = defaultdict(list)
        
        # Restore temperature model internal state (critical for deterministic replay)
        if 'temp_model_current_day' in s:
            self.temp_model.current_day = s['temp_model_current_day']
            self.temp_model.daily_avg_temp = s['temp_model_daily_avg_temp']
        
        # Reset forced shower index for new replay cycle
        self.forced_shower_index = 0
        
        # Reset step index for random state tracking
        self.current_step_index = 0
        
        # Reset shower events tracking for new replay cycle
        self.shower_events_this_cycle = []
        
        # Initialize replay verification log for this cycle
        self.replay_actual_events = {
            'washer_loads': [],
            'dishwasher_loads': [],
            'shower_events': []
        }
        
        # Reset cold event flags for the new replay cycle
        self.cold_event_in_ppo_cycle = False
        self.cold_shower_in_ppo_cycle = False
        self.washer_cold_event_in_ppo_cycle = False
        self.dishwasher_cold_event_in_ppo_cycle = False
        # Reset shortfall for new replay cycle (will be updated if cold event occurs)
        self.cold_shower_temp_shortfall = 0.0
        self.steps_since_ppo_update = 0
        
        # Reset category-specific worst cold event tracking for the new replay cycle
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
        
        # Reset persistent rollout state for the new replay cycle
        # These are used by the callback to decide if repeats are needed
        self.cold_event_in_ppo_rollout = False
        self.cold_shower_in_ppo_rollout = False
        self.washer_cold_event_in_ppo_rollout = False
        self.dishwasher_cold_event_in_ppo_rollout = False
        self.cold_shower_temp_shortfall_rollout = 0.0
        
        # Reset in_replay flag for new repeat
        # This ensures the first step of the new repeat uses repeat 0 temperatures
        self.in_replay = False
        
        return True

    def step(self, action) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Execute one time step with CORRECT ORDER OF OPERATIONS"""
        # CRITICAL: Save/restore random state BEFORE ANY random calls
        # This must happen before _check_vacation_status() and any other operations
        if self.replay_mode and hasattr(self, 'in_replay'):
            if not self.in_replay:
                # Repeat 0: Save random states at the VERY START of step
                self.repeat_0_random_states.append((random.getstate(), np.random.get_state()))
            else:
                # Repeat N: Restore random state from repeat 0 BEFORE any operations
                if self.current_step_index < len(self.repeat_0_random_states):
                    py_state, np_state = self.repeat_0_random_states[self.current_step_index]
                    random.setstate(py_state)
                    np.random.set_state(np_state)
                self.current_step_index += 1
        
        # UPDATE VACATION STATUS FIRST (before any heating control decisions)
        self._check_vacation_status()
        
        # No snapshot saving in step function - it's handled by the callback
        
        # Parse multi-discrete action
        heating_action = action[0]  # 0-4: heating level
        washer_delay_action = action[1]  # 0-19: delay action
        dishwasher_delay_action = action[2]  # 0-19: delay action
        
        # Convert to delay hours (0 to 7)
        washer_delay_hours = washer_delay_action  # 0 to 7
        dishwasher_delay_hours = dishwasher_delay_action  # 0 to 7
        
        actions = {
            'heating': heating_action,
            'washer_delay': washer_delay_hours,
            'dishwasher_delay': dishwasher_delay_hours
        }
        
        # Track if loads are generated this step (before household activities)
        washer_load_generated_this_step = False
        dishwasher_load_generated_this_step = False
        
        # Track load transitions (False -> True = new load created)
        washer_load_transition = False  # True if washer_loaded transitions from False to True
        dishwasher_load_transition = False  # True if dishwasher_loaded transitions from False to True
        
        # VACATION HEATING CONTROL
        # During vacation: force heating based on preheating period
        if self.vacation_mode:
            if self.hours_until_return <= 0:
                # Vacation ended, no special control
                pass
            elif self.hours_until_return <= 12:
                # PREHEATING PERIOD (last 12 hours before return - extended from 6)
                # Use temperature-based thresholds to reach target of 54°C
                top_temp = np.mean(self.layer_temps[-2:])  # Top 2 layers
                if top_temp < 20:
                    heating_action = 4  # 4000W
                elif top_temp < 35:
                    heating_action = 3  # 3000W
                elif top_temp < 48:
                    heating_action = 2  # 2000W
                elif top_temp < 54:
                    heating_action = 1  # 1000W
                else:
                    heating_action = 0  # Target reached
            else:
                # REST OF VACATION (more than 6 hours until return)
                # Force no heating
                heating_action = 0
        
        # STEP 1: THERMAL DYNAMICS FIRST (heating operates throughout the full hour)
        # This includes: heat losses, heating element, conduction, and convection
        # This represents the continuous thermal processes over the entire hour

        # GRADUATED SAFETY RULE: Temperature-based heating reduction
        top_temp = np.mean(self.layer_temps[-2:])  # Top 2 layers
        bottom_temp = np.mean(self.layer_temps[:2])  # Bottom 2 layers
        avg_temp = np.mean(self.layer_temps)  # Average tank temperature
        
        # Check if any temperature exceeds thresholds
        max_temp = max(top_temp, bottom_temp, avg_temp, float(np.max(self.layer_temps)))
        
        # DEBUG: Print safety rule check
        if max_temp > 75.0:
            # CRITICAL: Temperature exceeds 75°C - force heating to 0
            heating_action = 0
        elif max_temp > 70.0:
            # HIGH: Temperature between 70-75°C
            # Heat level >= 2 is forced down 2 levels, others forced to 0
            if heating_action >= 2:
                heating_action = max(0, heating_action - 2)
            else:
                heating_action = 0
        elif max_temp > 65.0:
            # MODERATE: Temperature between 65-70°C
            # Any non-zero heat level is forced down 1 level
            if heating_action > 0:
                heating_action = heating_action - 1

        # Store actions for external access (e.g., testing)
        actions['heating'] = heating_action
        self.actions = actions

        self._simulate_thermal_dynamics(heating_action)
        
        # STEP 2: WATER USAGE AT END OF HOUR (after heating has occurred)
        # This represents discrete water usage events that happen at the end of the hour
        # The heater has already provided additional hot water during the hour
        
        # Track appliance water usage for this step
        appliance_water_usage = 0.0
        washer_started_this_step = False
        dishwasher_started_this_step = False
        
        # Update appliance states and apply water usage
        washer_delay_hours_actual = 0.0
        dishwasher_delay_hours_actual = 0.0
        washer_water_temp_at_start = 0.0
        dishwasher_water_temp_at_start = 0.0
        
        # APPLIANCE DELAY LOGIC (NEW)
        # The delay action is only meaningful when an appliance transitions from not-loaded to loaded
        # Once a delay is scheduled, subsequent delay actions are ignored until the appliance starts
        # After starting, there's a 3-hour cooldown before the appliance can be loaded again
        
        # Handle washer delay scheduling (only on first step after loading)
        if self.washer_loaded and not self.washer_running:
            if self.washer_scheduled_delay > 0:
                # Delay already scheduled - countdown
                self.washer_scheduled_delay -= 1
            elif not self.washer_delay_set_this_step:
                # This is the first step after loading - set the delay
                # (washer_delay_set_this_step tracks if we've already set a delay for this load)
                if washer_delay_hours == 0:
                    # Immediate start requested
                    self.washer_scheduled_delay = 0
                    # Will start below
                else:
                    # Schedule for future start
                    # Allow up to 7 hours (deadline penalty applies for >= 6h)
                    self.washer_scheduled_delay = washer_delay_hours
                # Freeze the delay value for this load cycle
                self.washer_frozen_delay = washer_delay_hours
                self.washer_delay_set_this_step = True

        # Handle dishwasher delay scheduling (only on first step after loading)
        if self.dishwasher_loaded and not self.dishwasher_running:
            if self.dishwasher_scheduled_delay > 0:
                # Delay already scheduled - countdown
                self.dishwasher_scheduled_delay -= 1
            elif not self.dishwasher_delay_set_this_step:
                # This is the first step after loading - set the delay
                # (dishwasher_delay_set_this_step tracks if we've already set a delay for this load)
                if dishwasher_delay_hours == 0:
                    # Immediate start requested
                    self.dishwasher_scheduled_delay = 0
                    # Will start below
                else:
                    # Schedule for future start
                    # Allow up to 7 hours (deadline penalty applies for >= 6h)
                    self.dishwasher_scheduled_delay = dishwasher_delay_hours
                # Freeze the delay value for this load cycle
                self.dishwasher_frozen_delay = dishwasher_delay_hours
                self.dishwasher_delay_set_this_step = True

        # Start appliances when delay reaches 0 or immediate start requested
        washer_should_start = (
            self.washer_loaded and 
            not self.washer_running and 
            self.washer_scheduled_delay == 0 and
            not self.vacation_mode 
        )

        dishwasher_should_start = (
            self.dishwasher_loaded and 
            not self.dishwasher_running and 
            self.dishwasher_scheduled_delay == 0 and
            not self.vacation_mode 
        )
        
        # WASHER: Start if conditions are met
        if washer_should_start:
            # Capture frozen delay (not hours_loaded)
            washer_delay_hours_actual = self.washer_frozen_delay
            
            # Capture water temperature at start time (top tank temperature)
            washer_water_temp_at_start = np.mean(self.layer_temps[-2:])
            
            # Start washer cycle
            self.washer_running = True
            self.washer_loaded = False
            self.washer_time_remaining = self.appliances['washer']['cycle_duration']
            self.washer_hours_loaded = 0.0
            self.washer_load_price = None
            self.washer_started_before_peak = False
            self.washer_scheduled_delay = 0  # Reset delay
            self.washer_delay_set_this_step = False  # Reset flag
            washer_started_this_step = True
            
            # Increment total washer cycle counter (only during first pass, not replays)
            if not getattr(self, 'in_replay', False):
                self.total_washer_cycles += 1
            
            # WASHER WATER MIXING: Calculate actual hot water usage
            # Washer mixes cold water with hot water to reach desired temperature
            total_washer_water = self.appliances['washer']['water_usage']
            desired_washer_temp = self.appliances['washer']['optimal_temp']
            
            if washer_water_temp_at_start > desired_washer_temp:
                # Washer will mix cold water to reach desired temperature
                cold_water_temp = self.inlet_water_temp
                temp_diff = washer_water_temp_at_start - cold_water_temp
                
                if temp_diff > 0.1:  # Minimum temperature difference for mixing
                    hot_water_ratio = (desired_washer_temp - cold_water_temp) / temp_diff
                    hot_water_ratio = max(0.0, min(1.0, hot_water_ratio))  # Clamp to [0, 1]
                else:
                    hot_water_ratio = 1.0
                
                # Calculate actual hot water usage
                actual_hot_water_used = total_washer_water * hot_water_ratio
            else:
                # Hot water is at or below desired temperature - use all hot water
                actual_hot_water_used = total_washer_water
                hot_water_ratio = 1.0
            
            # Use hot water for washing (AFTER thermal dynamics)
            appliance_water_usage += actual_hot_water_used
            self._simulate_water_usage(actual_hot_water_used)
            
        # DISHWASHER: Start if conditions are met
        if dishwasher_should_start:
            # Capture frozen delay (not hours_loaded)
            dishwasher_delay_hours_actual = self.dishwasher_frozen_delay
            
            # Capture water temperature at start time (top tank temperature)
            dishwasher_water_temp_at_start = np.mean(self.layer_temps[-2:])
            
            # Start dishwasher cycle
            self.dishwasher_running = True
            self.dishwasher_loaded = False
            self.dishwasher_time_remaining = self.appliances['dishwasher']['cycle_duration']
            self.dishwasher_hours_loaded = 0.0
            self.dishwasher_load_price = None
            self.dishwasher_started_before_peak = False
            self.dishwasher_scheduled_delay = 0  # Reset delay
            self.dishwasher_delay_set_this_step = False  # Reset flag
            dishwasher_started_this_step = True
            
            # Increment total dishwasher cycle counter (only during first pass, not replays)
            if not getattr(self, 'in_replay', False):
                self.total_dishwasher_cycles += 1
            
            # DISHWASHER WATER MIXING: Calculate actual hot water usage
            # Dishwasher mixes cold water with hot water to reach desired temperature
            total_dishwasher_water = self.appliances['dishwasher']['water_usage']
            desired_dishwasher_temp = self.appliances['dishwasher']['optimal_temp']
            
            if dishwasher_water_temp_at_start > desired_dishwasher_temp:
                # Dishwasher will mix cold water to reach desired temperature
                cold_water_temp = self.inlet_water_temp
                temp_diff = dishwasher_water_temp_at_start - cold_water_temp
                
                if temp_diff > 0.1:  # Minimum temperature difference for mixing
                    hot_water_ratio = (desired_dishwasher_temp - cold_water_temp) / temp_diff
                    hot_water_ratio = max(0.0, min(1.0, hot_water_ratio))  # Clamp to [0, 1]
                else:
                    hot_water_ratio = 1.0
                
                # Calculate actual hot water usage
                actual_hot_water_used = total_dishwasher_water * hot_water_ratio
            else:
                # Hot water is at or below desired temperature - use all hot water
                actual_hot_water_used = total_dishwasher_water
                hot_water_ratio = 1.0
            
            # Use hot water for dishwashing (AFTER thermal dynamics)
            appliance_water_usage += actual_hot_water_used
            self._simulate_water_usage(actual_hot_water_used)
            
        # Simulate household activities (showers - AFTER thermal dynamics)
        shower_events, appliance_events, washer_load_generated_this_step, dishwasher_load_generated_this_step = self._simulate_household_activities()
        
        # PPO-REPLAY: Detect cold events during the PPO cycle
        # Track cold events for the current 256-step PPO cycle
        # Always run detection (not just when replay_mode) so callback can check persistent state
        if not self.vacation_mode:
            # Check showers for cold events
            for event in shower_events:
                if event.get('actual_temp', 999) < event.get('desired_temp', 0):
                    self.cold_event_in_ppo_cycle = True
                    self.cold_shower_in_ppo_cycle = True  # Shower cold event
                    # Track temperature shortfall for this cold shower
                    shortfall = event.get('desired_temp', 0) - event.get('actual_temp', 999)
                    self.cold_shower_temp_shortfall = shortfall
                    # Also update persistent rollout state
                    self.cold_event_in_ppo_rollout = True
                    self.cold_shower_in_ppo_rollout = True
                    self.cold_shower_temp_shortfall_rollout = self.cold_shower_temp_shortfall
                    
                    # Track worst cold event by category (shower)
                    # Always update when a shower cold event occurs (not just when it's the worst)
                    if self.worst_shower_cold_type == 'none' or shortfall > self.worst_shower_cold_shortfall:
                        self.worst_shower_cold_type = 'shower'
                        self.worst_shower_cold_shortfall = shortfall
                        self.worst_shower_cold_temp = event.get('actual_temp', 999)
                        self.worst_shower_cold_hour = self.ppo_cycle_day * 24 + self.hour_of_day
                        self.worst_shower_cold_delay = 0  # Showers don't have delay
                    
            # Check washer start for cold water (< 54°C)
            if washer_started_this_step:
                if washer_water_temp_at_start < 54.0:
                    self.cold_event_in_ppo_cycle = True
                    self.washer_cold_event_in_ppo_cycle = True  # Washer cold event
                    # Also update persistent rollout state
                    self.cold_event_in_ppo_rollout = True
                    self.washer_cold_event_in_ppo_rollout = True
                    
                    shortfall = 54.0 - washer_water_temp_at_start
                    
                    # Track worst cold event by category (washer)
                    # Always update when a washer cold event occurs (not just when it's the worst)
                    if self.worst_washer_cold_type == 'none' or shortfall > self.worst_washer_cold_shortfall:
                        self.worst_washer_cold_type = 'washer'
                        self.worst_washer_cold_shortfall = shortfall
                        self.worst_washer_cold_temp = washer_water_temp_at_start
                        self.worst_washer_cold_hour = self.ppo_cycle_day * 24 + self.hour_of_day
                        self.worst_washer_cold_delay = self.washer_frozen_delay if hasattr(self, 'washer_frozen_delay') else 0
            # Check dishwasher start for cold water (< 49°C)
            if dishwasher_started_this_step:
                if dishwasher_water_temp_at_start < 49.0:
                    self.cold_event_in_ppo_cycle = True
                    self.dishwasher_cold_event_in_ppo_cycle = True  # Dishwasher cold event
                    # Also update persistent rollout state
                    self.cold_event_in_ppo_rollout = True
                    self.dishwasher_cold_event_in_ppo_rollout = True
                    
                    shortfall = 49.0 - dishwasher_water_temp_at_start
                    
                    # Track worst cold event by category (dishwasher)
                    
                    # Track worst cold event by category (dishwasher)
                    # Always update when a dishwasher cold event occurs (not just when it's the worst)
                    if self.worst_dishwasher_cold_type == 'none' or shortfall > self.worst_dishwasher_cold_shortfall:
                        self.worst_dishwasher_cold_type = 'dishwasher'
                        self.worst_dishwasher_cold_shortfall = shortfall
                        self.worst_dishwasher_cold_temp = dishwasher_water_temp_at_start
                        self.worst_dishwasher_cold_hour = self.ppo_cycle_day * 24 + self.hour_of_day
                        self.worst_dishwasher_cold_delay = self.dishwasher_frozen_delay if hasattr(self, 'dishwasher_frozen_delay') else 0
        
        # Detect load transitions (False -> True = new load created)
        # This is used for accurate load counting in evaluation
        # IMPORTANT: Record the hour BEFORE time update
        washer_load_transition_hour = self.hour_of_day
        dishwasher_load_transition_hour = self.hour_of_day
        
        if self.washer_loaded and not self.prev_washer_loaded:
            washer_load_transition = True
            # DEBUG: Print washer load transition
            # print(f"DEBUG: Washer load transition at hour {washer_load_transition_hour}, day_of_week {self.day_of_week}")
        if self.dishwasher_loaded and not self.prev_dishwasher_loaded:
            dishwasher_load_transition = True
        
        # Update previous load states for next step
        self.prev_washer_loaded = self.washer_loaded
        self.prev_dishwasher_loaded = self.dishwasher_loaded
        
        # Track temperatures (cumulative for averaging) - only during first pass, not replays
        avg_tank_temp = np.mean(self.layer_temps)
        top_tank_temp = np.mean(self.layer_temps[-2:])
        bottom_tank_temp = np.mean(self.layer_temps[:2])
        
        if not getattr(self, 'in_replay', False):
            self.total_avg_temp_sum += avg_tank_temp
            self.total_top_temp_sum += top_tank_temp
            self.total_bottom_temp_sum += bottom_tank_temp
            self.total_temp_samples += 1
        
        # Calculate reward
        reward, reward_components = self._calculate_reward(actions, shower_events, appliance_events)
        
        # Update time and environmental conditions (including temperatures)
        self._update_time_and_environment()
        
        # Update appliance timers
        self._update_appliance_timers()
        
        # Update people states
        self._update_people_states()
        
        # Track steps since PPO update
        self.steps_since_ppo_update += 1
        
        # PPO-REPLAY: End of PPO cycle detection
        # Cold event flags (cold_event_in_ppo_cycle, cold_shower_in_ppo_cycle, etc.)
        # are checked by the callback's _on_rollout_end() to trigger replay
        
        # Episode termination
        self.current_step += 1
        terminated = self.current_step >= self.max_steps
        truncated = False
        
        # Prepare info
        info = {
            'reward_components': reward_components,
            'shower_events': shower_events,
            'appliance_events': appliance_events,
            'washer_started': washer_started_this_step,
            'washer_delay_hours': washer_delay_hours_actual,
            'washer_water_temp': washer_water_temp_at_start,
            'washer_load_generated': washer_load_generated_this_step,
            'washer_load_transition': washer_load_transition,  # NEW: Load transition flag
            'washer_load_transition_hour': washer_load_transition_hour,  # NEW: Hour when load transition occurred
            'washer_scheduled_delay': self.washer_scheduled_delay,  # NEW: Current scheduled delay
            'dishwasher_started': dishwasher_started_this_step,
            'dishwasher_delay_hours': dishwasher_delay_hours_actual,
            'dishwasher_water_temp': dishwasher_water_temp_at_start,
            'dishwasher_load_generated': dishwasher_load_generated_this_step,
            'dishwasher_load_transition': dishwasher_load_transition,  # NEW: Load transition flag
            'dishwasher_load_transition_hour': dishwasher_load_transition_hour,  # NEW: Hour when load transition occurred
            'dishwasher_scheduled_delay': self.dishwasher_scheduled_delay,  # NEW: Current scheduled delay
            'washer_loaded_today': self.washer_loaded_today,
            'dishwasher_loaded_today': self.dishwasher_loaded_today,
            'energy_cost': reward_components.get('energy', 0),
            'total_energy_cost': self.total_energy_cost,
            'daily_cost_accumulator': self.daily_cost_accumulator,
            'running_avg_daily_cost': self.running_avg_daily_cost,
            'comfort_violations': self.comfort_violations,
            'appliance_failures': self.appliance_failures,
            'avg_tank_temp': np.mean(self.layer_temps),
            'top_tank_temp': np.mean(self.layer_temps[-2:]),
            'bottom_tank_temp': np.mean(self.layer_temps[:2]),
            'electricity_price': self.electricity_prices[self.hour_of_day],
            'vacation_mode': self.vacation_mode,
            'vacation_type': self.vacation_type,
            'vacation_just_started': self.vacation_just_started,
            'vacation_just_ended': self.vacation_just_ended,
            'hours_until_return': self.hours_until_return,
            'ambient_temp': self.ambient_temp,
            'inlet_water_temp': self.inlet_water_temp,
            'day_of_year': self.day_of_year,
            'day_of_week': self.day_of_week,
            'hour_of_day': self.hour_of_day,
            'year': self.year,
            # Activity tracking (cumulative averages)
            'total_showers': self.total_showers,
            'total_washer_cycles': self.total_washer_cycles,
            'total_dishwasher_cycles': self.total_dishwasher_cycles,
            'total_washer_missed': self.total_washer_missed,
            'total_dishwasher_missed': self.total_dishwasher_missed,
            'total_days': self.total_days,
            'non_vacation_days': self.non_vacation_days,
            'avg_showers_per_day': self.total_showers / max(1, self.non_vacation_days),
            'avg_washer_per_day': self.total_washer_cycles / max(1, self.non_vacation_days),
            'avg_dishwasher_per_day': self.total_dishwasher_cycles / max(1, self.non_vacation_days),
            'avg_washer_missed_per_day': self.total_washer_missed / max(1, self.non_vacation_days),
            'avg_dishwasher_missed_per_day': self.total_dishwasher_missed / max(1, self.non_vacation_days),
            # Temperature tracking (cumulative averages)
            'avg_tank_temp_overall': self.total_avg_temp_sum / max(1, self.total_temp_samples),
            'avg_top_temp_overall': self.total_top_temp_sum / max(1, self.total_temp_samples),
            'avg_bottom_temp_overall': self.total_bottom_temp_sum / max(1, self.total_temp_samples),
            'heating_action_applied': heating_action,  # Actual heating applied (after vacation control)
        }
        
        # PPO-REPLAY: Add PPO cycle replay state to info dict
        if self.replay_mode:
            info['replay_mode'] = True
            info['cold_event_in_ppo_cycle'] = self.cold_event_in_ppo_cycle
            info['cold_shower_in_ppo_cycle'] = self.cold_shower_in_ppo_cycle
            info['washer_cold_event_in_ppo_cycle'] = self.washer_cold_event_in_ppo_cycle
            info['dishwasher_cold_event_in_ppo_cycle'] = self.dishwasher_cold_event_in_ppo_cycle
            info['cold_shower_temp_shortfall'] = self.cold_shower_temp_shortfall
            # Also include persistent rollout state
            info['cold_event_in_ppo_rollout'] = self.cold_event_in_ppo_rollout
            info['cold_shower_in_ppo_rollout'] = self.cold_shower_in_ppo_rollout
            info['washer_cold_event_in_ppo_rollout'] = self.washer_cold_event_in_ppo_rollout
            info['dishwasher_cold_event_in_ppo_rollout'] = self.dishwasher_cold_event_in_ppo_rollout
            info['cold_shower_temp_shortfall_rollout'] = self.cold_shower_temp_shortfall_rollout
            info['total_cold_event_cycles'] = self.total_cold_event_cycles
            info['solved_cold_event_cycles'] = self.solved_cold_event_cycles
            info['total_repeats_for_cold_events'] = self.total_repeats_for_cold_events
            info['repeats_per_cold_event'] = self.repeats_per_cold_event.copy()
        else:
            info['replay_mode'] = False
        
        return self._get_observation(), reward, terminated, truncated, info
        
    def _update_time_and_environment(self):
        """Update time-based variables and environmental conditions"""
        self.hour_of_day = (self.hour_of_day + 1) % 24
        
        if self.hour_of_day == 0:  # New day
            # Increment ppo_cycle_day when transitioning to a new day
            # This ensures ppo_cycle_day stays 0-7 throughout the rollout
            self.ppo_cycle_day = (self.ppo_cycle_day + 1) % 8
            
            # Update previous day appliance status
            # Note: These flags are set based on whether a cycle was COMPLETED yesterday
            # They will be updated at the end of today when we know if cycles completed
            
            # Reset appliance completion flags for next day
            self.washer_cycle_completed_yesterday = False
            self.dishwasher_cycle_completed_yesterday = False
            
            # Check if simultaneous start happened yesterday and increment counter
            # Only count stats during first pass, not replays
            if not getattr(self, 'in_replay', False):
                if self.simultaneous_start_today:
                    self.total_simultaneous_start_days += 1
                
                # Track days when both appliances were loaded
                if self.washer_loaded_today and self.dishwasher_loaded_today:
                    self.total_both_loaded_days += 1
                    # Track if dishwasher started before washer (only when both started)
                    if self.washer_started_today and self.dishwasher_started_today:
                        if self.dishwasher_start_hour_today < self.washer_start_hour_today:
                            self.total_dishwasher_before_washer_days += 1
            
            # Reset simultaneous start flag for new day
            self.simultaneous_start_today = False
            self.washer_started_today = False
            self.dishwasher_started_today = False
            self.washer_start_hour_today = -1
            self.dishwasher_start_hour_today = -1
            
            # Increment total days counter (only during first pass, not replays)
            if not getattr(self, 'in_replay', False):
                self.total_days += 1
            
            # Increment non-vacation days counter (only if not on vacation and not replay)
            if not self.vacation_mode and not getattr(self, 'in_replay', False):
                self.non_vacation_days += 1
            
            # Update running average of daily electrical cost (only during first pass)
            if not getattr(self, 'in_replay', False):
                self.total_steps += 1
                if self.total_steps == 1:
                    # First day
                    self.running_avg_daily_cost = self.daily_cost_accumulator
                else:
                    # Running average: (old_avg * (n-1) + new_value) / n
                    self.running_avg_daily_cost = (
                        (self.running_avg_daily_cost * (self.total_steps - 1) + self.daily_cost_accumulator) 
                        / self.total_steps
                    )
            
            # Reset daily accumulator for new day
            self.daily_cost_accumulator = 0.0
            
            self.day_of_week = (self.day_of_week + 1) % 7
            self.day_of_year += 1
            
            # Handle year transition
            if self.day_of_year > 365:
                self.day_of_year = 1
                self.year += 1
                # Day of week automatically continues (Dec 31 + 1 = Jan 1 next year)
        
        # Check if we should set in_replay flag BEFORE temperature logic
        # This ensures temperatures are appended to the correct list
        if getattr(self, '_set_in_replay_next_step', False):
            self.in_replay = True
            self._set_in_replay_next_step = False
        
        # Update temperatures using San Jose temperature model
        # BUT: During repeats, use saved temperatures from repeat 0 instead of regenerating with noise
        if self.replay_mode and hasattr(self, 'in_replay') and self.in_replay:
            # Repeat N: Use saved temperatures from repeat 0
            if len(self.repeat_0_temperatures) > 0:
                step_index = len(self.current_repeat_temperatures)
                if step_index < len(self.repeat_0_temperatures):
                    # Use saved temperatures directly - skip temp_model.update()
                    saved_ambient, saved_inlet = self.repeat_0_temperatures[step_index]
                    self.ambient_temp = saved_ambient
                    self.inlet_water_temp = saved_inlet
                    # Still need daily_avg_temp from the model
                    temps = self.temp_model.update(self.day_of_year, self.hour_of_day)
                    self.daily_avg_temp = temps['daily_avg_temp']
                else:
                    # Fallback: use normal temperature model if we run out of saved temperatures
                    temps = self.temp_model.update(self.day_of_year, self.hour_of_day)
                    self.ambient_temp = temps['ambient_temp']
                    self.inlet_water_temp = temps['inlet_water_temp']
                    self.daily_avg_temp = temps['daily_avg_temp']
            else:
                # No saved temperatures yet, use normal model
                temps = self.temp_model.update(self.day_of_year, self.hour_of_day)
                self.ambient_temp = temps['ambient_temp']
                self.inlet_water_temp = temps['inlet_water_temp']
                self.daily_avg_temp = temps['daily_avg_temp']
        else:
            # Repeat 0: Use normal temperature model and save temperatures
            temps = self.temp_model.update(self.day_of_year, self.hour_of_day)
            self.ambient_temp = temps['ambient_temp']
            self.inlet_water_temp = temps['inlet_water_temp']
            self.daily_avg_temp = temps['daily_avg_temp']
        
        # Temperature tracking for repeat verification
        if self.replay_mode and hasattr(self, 'in_replay'):
            if not self.in_replay:
                # Repeat 0: Save temperatures
                self.repeat_0_temperatures.append((self.ambient_temp, self.inlet_water_temp))
            else:
                # Repeat N: Track temperatures (already forced above)
                self.current_repeat_temperatures.append((self.ambient_temp, self.inlet_water_temp))
        
        # Handle year transition - regenerate vacations for new year
        if self.day_of_year == 1 and self.hour_of_day == 0:
            self.vacations = self._generate_vacations(self.year)
        
        # Check vacation status based on current date
        self._check_vacation_status()
                
    def _update_appliance_timers(self):
        """Update appliance running timers, loading times, and cooldowns"""
        # Note: Each step() is 1 hour, so use 1.0 for time increments (not self.dt which is for thermal substeps)
        
        # Update running appliances
        if self.washer_running:
            self.washer_time_remaining -= 1.0  # 1 hour per step
            if self.washer_time_remaining <= 0:
                self.washer_running = False
                self.washer_time_remaining = 0.0
                self.washer_cycle_completed_yesterday = True  # Mark cycle as completed for next day
                # Start 3-hour cooldown after completion
                self.washer_cooldown_hours = 3.0
                
        if self.dishwasher_running:
            self.dishwasher_time_remaining -= 1.0  # 1 hour per step
            if self.dishwasher_time_remaining <= 0:
                self.dishwasher_running = False
                self.dishwasher_time_remaining = 0.0
                # Don't reset dishwasher_load_hour - we need it for repeats!
                self.dishwasher_cycle_completed_yesterday = True  # Mark cycle as completed for next day
                # Start 3-hour cooldown after completion
                self.dishwasher_cooldown_hours = 3.0
                
        # Update cooldown timers
        if self.washer_cooldown_hours > 0:
            self.washer_cooldown_hours -= 1.0  # 1 hour per step
            self.washer_cooldown_hours = max(0, self.washer_cooldown_hours)
            
        if self.dishwasher_cooldown_hours > 0:
            self.dishwasher_cooldown_hours -= 1.0  # 1 hour per step
            self.dishwasher_cooldown_hours = max(0, self.dishwasher_cooldown_hours)
                
        # Update loading times
        if self.washer_loaded:
            self.washer_hours_loaded += 1.0  # 1 hour per step
            
        if self.dishwasher_loaded:
            self.dishwasher_hours_loaded += 1.0  # 1 hour per step
            
    def _update_people_states(self):
        """Update household member states"""
        for person_id in range(self.num_people):
            person_state = self.people_state[person_id]
            
            # Update time since last shower (1 hour per step, not self.dt)
            if not person_state['shower_taken_this_step']:
                person_state['last_shower_hours'] += 1.0  # 1 hour per step
                person_state['last_shower_elapsed_hours'] = person_state.get('last_shower_elapsed_hours', 0.0) + 1.0
            else:
                person_state['shower_taken_this_step'] = False