# Rewards and Penalties System

This document describes the reward function used to train the RL agent for smart water heater control.

## Overview

The total reward is a weighted sum of seven components:

```
Total Reward = 20.0 × Energy
             +  2.0 × Comfort
             +  1.0 × Efficiency
             +  0.5 × Appliances
             +  0.5 × Scheduling
             +  1.0 × Mixing Efficiency
             +  2.0 × Vacation
```

| Component | Weight | Purpose |
|-----------|--------|---------|
| Energy | 20.0 | Minimize electricity cost |
| Comfort | 2.0 | Ensure comfortable showers |
| Efficiency | 1.0 | Maintain optimal tank temperatures (53°C day / 43°C night) |
| Appliances | 0.5 | Smart appliance scheduling with time-slot awareness |
| Scheduling | 0.5 | Time-based heating optimization |
| Mixing Efficiency | 1.0 | Maintain mixing temperature for appliances |
| Vacation | 2.0 | Vacation mode optimization |

---

## 1. Energy Cost (Weight: 20.0)

Penalizes electricity consumption proportionally to the current price.

```
energy_used = power_level / 1000  # kWh per hour
energy_cost = energy_used × electricity_price
reward = -energy_cost
```

| Heating Level | Power | Energy/Hour | Cost at $0.24 | Cost at $0.40 |
|---------------|-------|-------------|---------------|---------------|
| 0 | 0W | 0 kWh | $0.00 | $0.00 |
| 1 | 1000W | 1 kWh | $0.24 | $0.40 |
| 2 | 2000W | 2 kWh | $0.48 | $0.80 |
| 3 | 3000W | 3 kWh | $0.72 | $1.20 |
| 4 | 4000W | 4 kWh | $0.96 | $1.60 |

---

## 2. Comfort (Weight: 2.0)

Rewards comfortable showers and penalizes cold showers with a quadratic penalty. The penalty is **5x stronger during repeat cycles triggered by shower cold events**, forcing the model to prioritize fixing cold shower issues.

### Shower Multiplier

The multiplier reduces the reward/penalty magnitude when hot water demand is expected to be high (appliances competing for hot water):

| Condition | Multiplier |
|-----------|------------|
| 2+ simultaneous showers | 0.4 |
| Both appliances loaded | 0.4 |
| One appliance loaded | 0.15 |
| No appliances loaded | 0.1 |

### Temperature-Based Rewards

Comfortable shower (temp ≥ desired):
```
reward = +10.0 × multiplier
```

Cold shower (temp < desired) — unified quadratic penalty:
```
penalty = -(deficit²) × multiplier × penalty_multiplier
```

Where `penalty_multiplier` is:
- **5.0** when in repeat mode due to shower cold event (strongly encourages fixing cold showers)
- **1.0** otherwise (normal training)

Example penalties:
- 1°C deficit, no appliances: -(1²) × 0.1 × 1.0 = -0.1
- 1°C deficit, repeat mode: -(1²) × 0.1 × 5.0 = -0.5
- 3°C deficit, no appliances: -(3²) × 0.1 × 1.0 = -0.9
- 3°C deficit, repeat mode: -(3²) × 0.1 × 5.0 = -4.5

---

## 3. Temperature Efficiency (Weight: 1.0)

Maintains optimal tank temperatures with separate day/night goals and an overheating penalty.

### Overheating Penalty (avg_temp > 62°C)

```
penalty = -(excess_temp ^ 1.5)
```

### Daytime Goal (Midnight–3 AM, 6 AM–Midnight): 56°C

```
efficiency_reward += 20 - |avg_temp - 56|
```

| Temperature | Reward |
|-------------|--------|
| 56°C (goal) | +20.0 |
| 51°C or 61°C | +15.0 |
| 46°C or 66°C | +10.0 |
| 36°C or 76°C | 0.0 |

### Nighttime Goal (3 AM–6 AM): 48°C

Same reward curve centered on 48°C.

---

## 4. Appliances (Weight: 0.5)

Optimizes appliance scheduling through five sub-rewards that work together.

### 4.1 Time Slot Scoring

A unified scoring function used by all appliance-related rewards:

| Hour | Category | Dishwasher | Washer |
|------|----------|------------|--------|
| 0–1 | Best dishwasher | +8.0 | +4.0 |
| 1–3 | Good off-peak | +3.0 | +3.0 |
| 3–5 | Deep sleep (avoid) | -6.0 | -6.0 |
| 5–8 | OK morning | +1.0 | +1.0 |
| 8–15 | Neutral daytime | 0.0 | 0.0 |
| 15–20 | Peak electricity (avoid) | -8.0 | -8.0 |
| 20–22 | Good evening | +3.0 | +3.0 |
| 22–24 | Best washer | +3.0 | +6.0 |

### 4.2 Delay Quality Reward

Evaluated once when the agent chooses a delay for a loaded appliance. Uses the frozen delay value (captured at load time).

Deadline cutoff — if frozen delay ≥ 4 hours:
```
penalty = -(5.0 + (delay - 4)^1.5 × 10.0)
# No other delay rewards apply
```

Immediate start (delay = 0):
- Temperature readiness reward (quadratic, clamped to [-40, +40]):
  ```
  if temp_readiness ≥ 1.0:  reward += 10.0 × temp_readiness²
  else:                      reward -= 10.0 × (1/temp_readiness)²
  ```
- Plus the time slot score for the current hour

Delayed start (delay > 0, < 4):
- Time slot score for the predicted start hour
- +3.0 bonus if the delay moves to a better time slot

### 4.3 Peak Avoidance Reward

Applied to all delay decisions (immediate or delayed) when the load transition occurs between 9 AM and 8 PM (hours 9–20). This window covers any load that could potentially start during peak electricity hours depending on the chosen delay.

Peak hours: 16–20 (4 PM to 8:59 PM). Hour 21 (9 PM) is off-peak.

| Predicted Start Hour | Reward |
|---------------------|--------|
| Before 4 PM (< 16) or after 8 PM (≥ 21) | +8.0 |
| During peak (16–20) | -8.0 |

Loads outside the 9 AM–8 PM window receive no peak avoidance reward.

### 4.4 Timing Window Bonus

One-time bonus when an appliance actually starts running: the time slot score for that hour.

### 4.5 Temperature Preparation Reward

Rewards maintaining temperature when an appliance will start soon:

```
urgency: 1.0 (delay = 0), 0.8 (≤ 2h), 0.5 (≤ 4h), 0.2 (> 4h)
temp_readiness = (top_temp - ambient) / (optimal_temp - ambient)
reward = temp_readiness × urgency × 5.0  # Up to +5.0
```

### 4.6 Deadline Penalty (Standalone)

Applied separately from the delay quality reward, using the same frozen delay value:

```
if frozen_delay ≥ 4:
    penalty = -(5.0 + (delay - 4)^1.5 × 10.0)
```

### 4.7 Cold Start Penalties

When appliances start with cold water (top_temp < 54°C):

| Scenario | Penalty |
|----------|---------|
| Washer starts cold, dishwasher loaded | -(deficit²) × 0.2 |
| Dishwasher starts cold, washer loaded | -(deficit²) × 0.2 |
| Both loaded, water cold | -(deficit²) × 0.15 |

### 4.8 Appliance Staggering

Encourages spreading appliance starts to avoid depleting hot water.

At delay decision time (both loaded, neither running) — compares predicted start hours using circular distance:

| Hour Gap | Reward |
|----------|--------|
| ≥ 3 hours | +5.0 |
| 2 hours | +3.0 |
| 1 hour | 0.0 |
| Same hour | -5.0 |

Washer-before-dishwasher ordering:

| Scenario | Reward |
|----------|--------|
| Washer starts 1–12 hours before dishwasher | +4.0 |
| Washer starts after dishwasher | -4.0 |

At actual start time — simultaneous running penalty:

| Scenario | Penalty |
|----------|---------|
| Washer starts while dishwasher running | -8.0 |
| Dishwasher starts while washer running | -8.0 |

---

## 5. Scheduling (Weight: 0.5)

Encourages smart heating schedules aligned with electricity pricing and household patterns.

### Off-Peak Heating Bonus
```
if price ≤ $0.24 and heating > 0:  bonus = heating_level × 2.0  # Up to +8.0
```

### Peak Avoidance Bonus
```
if price ≥ $0.40 and heating = 0:  bonus = +10.0
```

### Vacation Mode
```
if vacation and heating = 0:                                    bonus = +0.5
if vacation and 2 ≤ hours_until_return ≤ 6 and heating > 0:    bonus = +1.0
```

### Early Morning Schedule

2–4 AM (deep sleep) — reward for not heating if tank is warm enough:
```
if heating = 0 and top_temp > 44°C:  bonus = +5.0
```

5–8 AM (morning preparation) — reward for heating, scaled by previous-day inactivity:
```
bonus = +2.5 + inactivity_count × heating_level × 0.1
```
Inactivity count sums: +0.5 per person who didn't shower yesterday, +1.0 each for washer/dishwasher not loaded yesterday. Max bonus ≈ +4.9.

### Appliance Start Bonuses
```
if washer_just_started and not washer_loaded_yesterday:      bonus = +1.5
if dishwasher_just_started and not dishwasher_loaded_yesterday:  bonus = +1.0
```

---

## 6. Mixing Efficiency (Weight: 1.0)

Penalizes deviation from the optimal mixing temperature (60°C) when not on vacation. The penalty scales with how cold the inlet water is (harder to mix when inlet is cold).

```
target_temp = 60.0°C
temp_diff = |top_temp - target_temp|
cold_water_factor = max(0.1, target_temp - inlet_temp)

penalty = -(temp_diff) × (cold_water_factor / 20)^1.5 × 0.1
```

---

## 7. Vacation (Weight: 2.0)

The vacation system uses a three-tier approach with different mechanisms at different time horizons:

| Hours Until Return | Mechanism | Description |
|--------------------|-----------|-------------|
| > 12 | Forced off + no reward | Heating forced to 0; reward = 0 |
| 6–12 | Forced heating + no reward | System overrides agent with temperature-based heating; reward = 0 |
| 0–6 | Forced heating + reward | System overrides agent; reward encourages reaching 54°C |

### Forced Heating Control (0–12 hours until return)

The system overrides the agent's heating action based on current temperature:

| Top Temp | Forced Heating Level |
|----------|---------------------|
| < 20°C | 4 (4000W) |
| < 35°C | 3 (3000W) |
| < 48°C | 2 (2000W) |
| < 54°C | 1 (1000W) |
| ≥ 54°C | 0 (Off) |

### Vacation Reward (0–6 hours until return)

```
target_temp = 54.0°C
temp_diff = max(0, target_temp - top_temp)
reward = 50.0 - (temp_diff ^ 1.5)
```

### Rest of Vacation (> 12 hours until return)

Heating is forced to 0. Reward = 0. The agent learns to minimize heating through the energy cost component.
