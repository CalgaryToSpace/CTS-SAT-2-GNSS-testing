# GNSS-testing

## Radio occultation

**What it does:** `radio_occultation.py` turns GPS signals received by a satellite in low Earth orbit into vertical profiles of atmospheric refractivity, pressure and temperature, and into ionosphere electron density. It uses COSMIC-1 and COSMIC-2 data (folders `data`, `data_cosmic2`, `data_iono` and `data_geoid`) and checks its results against the official CDAAC profiles.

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

**What it does:** `attitude.py` turns GPS position logs from one or two antennas into position, velocity, speed, height and course. With two antennas it also gives the heading and pitch of the line between them, and in orbit its yaw and pitch relative to the flight direction. It reads NovAtel `BESTXYZ` and `ALIGNBSLNXYZ` lines, or a CSV with `t,x,y,z`.

**Why:** CTS-SAT-2 has a dual antenna receiver that works out heading by itself. This is our own version of that step, so we can check it.

**How:**

1. Read the log and keep only lines with a good checksum, fine receiver time and a computed solution.
2. Get the vector from antenna 1 to antenna 2, either from the receiver (`ALIGNBSLNXYZ`) or by subtracting the two antennas' positions.
3. Rotate it into east, north, up to get heading and pitch, and into the orbit frame to get yaw and pitch.
4. Mark an epoch good only if the expected angle error is under 5 degrees and the length matches the real antenna spacing.

Two antennas give two angles. Rotation about the line between them can't be seen.

**Data:** `attitude/data/GNSSdata-aug10.txt` is real CTS-SAT-1 data from Aug 10 2026 with one antenna (320 good fixes, about 511 km height and 7.68 km/s). Because there is no real two antenna log yet, the script makes up a second antenna 0.3 m away at a known angle with 3 mm noise. So position and velocity are real, but heading and pitch from this run are not.

**Accuracy:** Against the made up angle, yaw and pitch are within about 0.6 degrees (RMS), which is what 3 mm noise on 0.3 m allows. This only checks the noise behaviour, it is not a test on real hardware. Subtracting two ordinary position fixes does not work on a spacing this small, because each fix is only good to about a metre.

## Running

Each part has its own folder with its data, `radio_occultation` and `attitude`. From the top folder:

```
uv sync
uv run python radio_occultation/radio_occultation.py
uv run python attitude/attitude.py
```

Plots and results are saved in the same folder as the script. To use your own logs for attitude, change `LOG1`, `LOG2` and `BASELINE` at the top of `attitude.py`.

Checks:

```
uv run ruff format --check .
uv run ruff check .
uv run pyright
```
