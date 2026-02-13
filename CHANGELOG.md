# Changelog

All notable changes to this project will be documented in this file.

## [1.12] - 2026-02-10

### Changed
- **Temperature Thresholds (Progressive Tightening):**
  - Daytime optimal: 54°C → 52°C
  - Nighttime optimal: 44°C → 42°C
  - Overheating penalty threshold: 80°C → 60°C
  - Graduated safety rule: 95/90/85°C → 75/70/65°C
  - Intra-substep safety check: 95°C → 75°C

- **Efficiency Reward Logic:**
  - Penalty exponent: 2.0 → 1.5 (less aggressive)
  - Changed from subtraction to addition (`+=`) for combining penalty and goal reward

- **Immediate Appliance Start Reward:**
  - Changed from 3-tier logic to 2-tier quadratic functions
  - Old: `if temp_readiness >= 1.05: +8.0 * temp_readiness` (up to +7.6)
  - New: `if temp_readiness >= 1.0: +10.0 * temp_readiness**2` (up to +14.4 at 1.2)
  - Old: `else: -5.0`
  - New: `else: -10.0 * (1/temp_readiness)**2` (up to -40.0 at 0.5)

- **Peak-to-Offpeak Delay Reward:**
  - Increased from 4.0 to 10.0 to incentivize smart timing

- **Delay Quality Reward - Heating Condition:**
  - Added requirement that `heating_action > 0` for delay temperature reward
  - Prevents rewarding delays when heater isn't actually running

### Added
- Intra-substep safety check during thermal dynamics
- Heating action parameter to delay quality reward calculation
- Model versions V1.23 and V1.24 trained with updated logic

## [1.11] - 2026-02-08

### Changed
- Updated temperature penalty threshold from 74°C to 76°C
- Updated optimal temperature ranges:
  - Daytime: 47-57°C (was 45-55°C)
  - Nighttime: 43-53°C (was 41-51°C)
- Updated cold temperature threshold for appliances from 49°C to 52°C
- Extended appliance cooldown period from 2-6 AM to 2-8 AM

### Added
- New metrics for tracking worst cold temperature difference:
  - Worst shower cold temp diff (smart and non-smart)
  - Worst washer cold temp diff (smart and non-smart)
  - Worst dishwasher cold temp diff (smart and non-smart)

## [1.10] - 2026-02-08

### Changed
- Updated temperature penalty threshold from 70°C to 74°C

## [1.9] - 2026-02-08

### Added
- Appliance water mixing for washer and dishwasher
- Appliance mixing efficiency penalty
- 70°C temperature safety penalty

### Changed
- Updated temperature efficiency ranges:
  - Daytime: 45-55°C
  - Nighttime: 41-51°C (3-6 AM)

## [1.0] - 2026-02-01

### Added
- Initial release with PPO-based water heater control
- 10-layer stratified tank thermal model
- Smart appliance delay control
- Vacation mode with pre-heating
- Time-of-use electricity pricing
- Comprehensive training metrics and reporting
