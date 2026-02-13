# Stochastic Training Data Generation

This document explains how the simulation generates realistic household activity patterns for training.

---

## Household Configuration

### Family Composition

| Person | Base Shower Temp | Morning Prob | Evening Prob |
|--------|------------------|--------------|--------------|
| Person 1 | 39°C | 0.8 | 0.2 |
| Person 2 | 42°C | 0.3 | 0.7 |
| Person 3 | 40°C | 0.6 | 0.4 |
| Person 4 | 41°C | 0.5 | 0.5 |

### Shower Temperature Adjustments

The desired shower temperature is the base temperature plus seasonal and ambient adjustments:

| Season | Months | Adjustment |
|--------|--------|------------|
| Winter | Dec–Feb | +2.0°C |
| Spring | Mar–May | 0.0°C |
| Summer | Jun–Aug | -1.5°C |
| Fall | Sep–Nov | +1.0°C |

Ambient influence: `clamp((20 - ambient_temp) × 0.1, -2.0, +2.0)` — warmer weather leads to cooler shower preference.

---

## Shower Probability Model

### Base Probability by Time of Day

| Time Window | Probability |
|-------------|-------------|
| 6–9 AM | morning_prob × 0.5 |
| 6 PM | evening_prob × 0.15 |
| 7–10 PM | evening_prob × 0.45 |
| 1 AM | 0.005 |
| 2 AM | 0.003 |
| 3 AM | 0.001 |
| 4 AM | 0.005 |
| Other hours | 0.01 |

### Modifiers

| Modifier | Effect |
|----------|--------|
| Weekend (Sat/Sun) | × 1.2 |
| > 24h since last shower | × min(3.0, 1 + (hours_since - 24) / 24) |
| Showered yesterday | × 0.80 |
| Did not shower yesterday | × 1.25 |

### Constraints

- 4-hour cooldown between showers for the same person
- Maximum 2 showers per person per day

---

## Appliance Load Generation

### Washer

| Day Type | Time Window | Probability |
|----------|-------------|-------------|
| Weekday | 5–10 PM | 0.20 |
| Weekend | 9 AM–10 PM | 0.25 |
| Other times | — | 0.0 |

Previous day adjustment:
- Cycle completed yesterday → probability set to 0.10
- No cycle yesterday → probability × 1.10

Cooldown: 3 hours after cycle completion.

### Dishwasher

| Day Type | Time Window | Probability |
|----------|-------------|-------------|
| Any day | 8–11 PM | 0.30 |
| Weekend | 1–4 PM | 0.25 |
| Other times | — | 0.0 |

Previous day adjustment:
- Cycle completed yesterday → probability × 0.95
- No cycle yesterday → probability × 1.15

Cooldown: 3 hours after cycle completion.

---

## Vacation Generation

Vacations are generated once per simulated year:

| Type | Probability | Duration | Timing |
|------|-------------|----------|--------|
| Summer | 100% | 21–28 days | July 1 – Aug 5 start |
| Christmas | 50% | Variable | Sunday before Xmas to Dec 31 |
| Thanksgiving | 50% | 5 days | Wednesday before Thanksgiving |
| Labor Day | 40% | 7 days | First Monday of September |
| Presidents Day | 40% | 7 days | Third Monday of February |
| Ski | 30% | 9 days | First Saturday of February |
| Long Weekends | 25% each | 3 days | Friday–Sunday, Jan 15 – Dec 15 |

During vacation: no showers, no appliance loads, heating switches to vacation mode (see Rewards documentation for preheating details).

---

## Environmental Conditions (San Jose, CA)

### Ambient Temperature
```
daily_avg = 15.5 + 8.5 × sin(2π × (day_of_year - 80) / 365)
hourly_variation = 5 × sin(2π × (hour - 6) / 24)
ambient_temp = daily_avg + hourly_variation
```
Range: approximately 0.5°C to 28°C.

### Inlet Water Temperature
```
inlet_temp = 15.0 + 5 × sin(2π × (day_of_year - 80) / 365)
```
Range: approximately 10°C to 20°C.

---

## Electricity Pricing

| Period | Hours | Price ($/kWh) |
|--------|-------|---------------|
| Off-Peak | 12 AM – 4 PM | $0.24 |
| Peak | 4 PM – 9 PM | $0.40 |
| Off-Peak | 9 PM – 12 AM | $0.24 |

---

## State Tracking

At midnight (hour 0), the following are updated:
- `shower_taken_yesterday` for each person
- `washer_loaded_yesterday` / `dishwasher_loaded_yesterday`
- Daily counters reset

The simulation maintains continuity across episodes: time progresses continuously, appliance states are preserved, and vacation schedules persist for the entire year.

---

## Observation Vector

The RL agent receives a 40-element observation vector:

| Elements | Count | Description |
|----------|-------|-------------|
| Tank Temperatures | 3 | Average, top, bottom |
| Environment | 3 | Ambient temp, inlet temp, season |
| Time/Schedule | 5 | Hour, day of week, day of year, price, vacation |
| Household Members | 16 | 4 per person: at_home, shower_prob, desired_temp, hours_since_shower |
| Appliances | 6 | Washer/dishwasher: loaded, hours loaded, running |
| Previous Day Activity | 6 | 4 shower flags + washer/dishwasher loaded yesterday |
| Vacation Planning | 1 | Hours until return |
