# GNSS-testing

## Radio occultation

**What it does:** `radio_occultation.py` turns GPS signals received by a satellite in low Earth orbit into vertical profiles of atmospheric refractivity, pressure and temperature, and into ionosphere electron density. It uses COSMIC-1 and COSMIC-2 data (in `radio_occultation/`: `data`, `data_cosmic2`, `data_iono` and `data_geoid`) and checks its results against the official CDAAC profiles.

**Why:** As a GPS satellite sets behind the Earth, its signal passes through deeper and deeper layers of the atmosphere and bends. The amount of bending depends on air density, so measuring it tells us about the atmosphere. This gives accurate, high-resolution profiles anywhere on Earth, without balloons or ground stations.

**How:**

1. Read the signal phase and satellite orbits.
2. Filter the phase and take its rate of change to get the Doppler shift caused by the atmosphere.
3. Find the ray path that matches that Doppler shift, which gives the bending angle at each height. Low in the troposphere, wave optics is used instead.
4. Combine the L1 and L2 frequencies to remove the effect of the ionosphere.
5. Above 35 km, gradually replace the noisy data with a fitted US Standard Atmosphere model.
6. Apply an Abel inversion to convert bending angle into refractivity.
7. Get pressure from hydrostatic balance, then dry temperature from refractivity and pressure.

The L1 minus L2 phase also gives the ionosphere electron density (slant TEC, then an Abel inversion).

**Accuracy:** For the 4 COSMIC-1 and 8 COSMIC-2 test profiles, the median difference from CDAAC is within about 0.1% for refractivity (5-30 km) and within a few tenths of a K for temperature (5-20 km). Below 5 km the worst profile is about 5% off, and above 30 km temperature can be 5-7 K off. The electron density peak height is within 5 km for all 8 ionosphere profiles. This is a small sample from a single day per mission.

Method: "Standard RO Inversions in the Neutral Atmosphere" (Sokolovskiy, UCAR/CDAAC).

## Attitude determination

**What it does:** `attitude.py` gives position, velocity and course from NovAtel `BESTXYZ` logs, and the heading and pitch of a two antenna baseline. In orbit it also gives the baseline's yaw and pitch in the orbit frame. The baseline comes from `ALIGNBSLNXYZ`, or from the difference of two antennas' positions.

**Why:** CTS-SAT-2's OEM7720 is a dual antenna receiver and computes heading itself. This lets us check it and get the angles in the orbit frame.

**Data:** `attitude/data/GNSSdata-aug10.txt`, CTS-SAT-1 `BESTXYZ` from Aug 10 2026 (single antenna, 320 good fixes). With no real dual antenna log yet, the script adds a simulated second antenna 0.3 m away with 3 mm noise, so the position and velocity are real but the attitude is not.

**Accuracy:** Yaw and pitch come back within about 0.6 deg RMS of the simulated truth, as expected for 3 mm on 0.3 m. Differencing two code-based position fixes is not usable at this baseline length.

## Running

```
uv sync
uv run python radio_occultation/radio_occultation.py
uv run python attitude/attitude.py
```

Plots and results are saved next to each script. For other logs, set `LOG1`, `LOG2` and `BASELINE` at the top of `attitude.py`.
