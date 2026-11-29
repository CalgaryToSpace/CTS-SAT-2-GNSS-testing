# Heading, pitch and velocity from GNSS logs of one or two antennas
# Run with: uv run python attitude/attitude.py
# Data folder next to this file: data

import csv
import sys
import zlib
from datetime import UTC, datetime, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# folder of this file, the data folder is next to it
FOLDER = Path(__file__).parent if "__file__" in globals() else Path.cwd()

LOG1 = FOLDER / "data" / "GNSSdata-aug10.txt"  # antenna 1 log, real CTS-SAT-1 data
LOG2 = None  # antenna 2 log, if there is one
BASELINE = 0.30  # distance between the antennas, m

EARTH_SPIN = 7.2921151467e-5  # rad/s
A_E = 6378137.0  # WGS84 equatorial radius, m
E2 = 6.69437999014e-3  # WGS84 eccentricity squared
GPS_START = datetime(1980, 1, 6, tzinfo=UTC)


def crc_ok(line):
    # NovAtel puts a checksum after the *, this makes sure the line is not corrupted
    text, _, crc = line.strip().partition("*")
    try:
        return zlib.crc32(text[1:].encode(), 0xFFFFFFFF) ^ 0xFFFFFFFF == int(crc, 16)
    except ValueError:
        return False


def load_log(path):
    # returns two dictionaries keyed by GPS time in seconds
    # fixes: (position, velocity, position std), baselines: (vector, std)
    fixes, baselines = {}, {}
    path = Path(path)
    if path.suffix.lower() == ".csv":
        # csv with columns t,x,y,z in seconds and metres (earth fixed)
        with path.open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        t = np.array([float(r["t"]) for r in rows])
        pos = np.array([[float(r["x"]), float(r["y"]), float(r["z"])] for r in rows])
        # no velocity given, so use change in position
        vel = np.gradient(pos, t, axis=0)
        for i in range(len(t)):
            fixes[round(t[i], 3)] = (pos[i], vel[i], np.full(3, np.nan))
        return fixes, baselines

    for line in path.read_text(encoding="ascii", errors="ignore").splitlines():
        start = line.find("#")
        if start < 0 or not crc_ok(line[start:]):
            continue
        header, _, message = line[start:].partition(";")
        header = header.split(",")
        message = message.split("*")[0].split(",")
        name = header[0]
        if name not in ("#BESTXYZA", "#ALIGNBSLNXYZA"):
            continue
        if (
            header[4] not in ("FINESTEERING", "FINEBACKUPSTEERING")
            or message[0] != "SOL_COMPUTED"
        ):
            continue

        # week and seconds to seconds
        t = round(int(header[5]) * 604800 + float(header[6]), 3)
        values = np.array(message[2:8], float)  # x, y, z and their std
        if name == "#ALIGNBSLNXYZA":
            # the receiver's own antenna 1 to antenna 2 vector
            baselines[t] = (values[:3], values[3:])
        elif message[8] == "SOL_COMPUTED":
            fixes[t] = (values[:3], np.array(message[10:13], float), values[3:])
    return fixes, baselines


def lat_lon_height(r):
    # latitude (rad), longitude (rad) and height (m) above the WGS84 ellipsoid
    p = np.hypot(r[0], r[1])
    lat = np.arctan2(r[2], p * (1 - E2))
    for _ in range(6):
        n = A_E / np.sqrt(1 - E2 * np.sin(lat) ** 2)
        lat = np.arctan2(r[2] + E2 * n * np.sin(lat), p)
    n = A_E / np.sqrt(1 - E2 * np.sin(lat) ** 2)
    height = p * np.cos(lat) + r[2] * np.sin(lat) - n * (1 - E2 * np.sin(lat) ** 2)
    return lat, np.arctan2(r[1], r[0]), height


def enu_matrix(lat, lon):
    # rotates earth fixed xyz into east, north, up
    return np.array(
        [
            [-np.sin(lon), np.cos(lon), 0],
            [-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)],
            [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)],
        ]
    )


def orbit_matrix(r, v):
    # rotates earth fixed xyz into the orbit frame: x forward, y sideways, z down
    v_inertial = v + np.cross([0, 0, EARTH_SPIN], r)  # add back the Earth's rotation
    z = -r / np.linalg.norm(r)
    y = -np.cross(r, v_inertial)
    y = y / np.linalg.norm(y)
    return np.array([np.cross(y, z), y, z])


def fake_baselines(fixes):
    # made up second antenna, only used when there is no two antenna data
    rng = np.random.default_rng(1)
    t0 = min(fixes)
    baselines, truth = {}, {}
    for t, (pos, vel, _) in fixes.items():
        yaw = np.radians(15 + 20 * np.sin(2 * np.pi * (t - t0) / 600))  # swings slowly
        pitch = np.radians(5)
        b_orbit = BASELINE * np.array(
            [np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), -np.sin(pitch)]
        )
        # 3 mm carrier phase noise
        b = orbit_matrix(pos, vel).T @ b_orbit + rng.normal(0, 0.003, 3)
        baselines[t] = (b, np.full(3, 0.003))
        truth[t] = (np.degrees(yaw), np.degrees(pitch))
    return baselines, truth


def solve(fixes, baselines):
    results = []
    for t in sorted(fixes):
        pos, vel, _ = fixes[t]
        lat, lon, height = lat_lon_height(pos)
        rot = enu_matrix(lat, lon)
        v_east, v_north, v_up = rot @ vel
        row = {
            "gps_time": t,
            "utc": GPS_START + timedelta(seconds=t - 18),  # GPS is 18 s ahead of UTC
            "lat": np.degrees(lat),
            "lon": np.degrees(lon),
            "height_km": height / 1000,
            "v_east": v_east,
            "v_north": v_north,
            "v_up": v_up,
            "speed": np.linalg.norm(vel),
            "course": np.degrees(np.arctan2(v_east, v_north)) % 360,
            "baseline": np.nan,
            "heading": np.nan,
            "pitch": np.nan,
            "orbit_yaw": np.nan,
            "orbit_pitch": np.nan,
            "error_deg": np.nan,
            "good": False,
        }

        if t in baselines:
            b, b_std = baselines[t]
            length = np.linalg.norm(b)
            e, n, u = rot @ b
            noise = np.sqrt(np.mean(b_std**2))
            row["baseline"] = length
            row["heading"] = np.degrees(np.arctan2(e, n)) % 360  # clockwise from north
            row["pitch"] = np.degrees(np.arctan2(u, np.hypot(e, n)))  # up from level
            if height > 100e3:  # orbit angles only make sense in orbit
                x, y, z = orbit_matrix(pos, vel) @ b
                row["orbit_yaw"] = np.degrees(np.arctan2(y, x))
                row["orbit_pitch"] = np.degrees(np.arctan2(-z, np.hypot(x, y)))
            row["error_deg"] = np.degrees(np.arctan(noise / BASELINE))
            # only trust it if the error is small and the length matches the real antennas
            row["good"] = bool(
                row["error_deg"] < 5 and abs(length - BASELINE) < 3 * noise + 0.005
            )
        results.append(row)
    return results


def show(png):
    # saves the figure next to this file, in a notebook it is also shown
    plt.tight_layout()
    plt.savefig(FOLDER / png, dpi=120)
    if "ipykernel" in sys.modules:
        plt.show()
    else:
        plt.close()
    print("saved " + png)


def plot(results, truth):
    times = [r["utc"] for r in results]

    def column(name):
        return [r[name] for r in results]

    # in orbit show orbit angles, on the ground show heading and pitch
    names = (
        ["orbit_yaw", "orbit_pitch"]
        if np.isfinite(column("orbit_yaw")).any()
        else ["heading", "pitch"]
    )

    _, ax = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    for i, name in enumerate(names):
        ax[i].plot(times, column(name), ".", color="lightgray", label="not good")
        ax[i].plot(
            times,
            [r[name] if r["good"] else np.nan for r in results],
            ".",
            label="good",
        )
        if truth:
            ax[i].plot(
                times,
                [truth[r["gps_time"]][i] for r in results],
                "k.",
                ms=2,
                label="fake truth",
            )
        ax[i].set_ylabel(name + " (deg)")
        ax[i].legend()
    ax[2].plot(times, column("baseline"), ".")
    ax[2].axhline(BASELINE, color="k")
    ax[2].set_ylabel("baseline length (m)")
    ax[2].tick_params(axis="x", rotation=45)
    show("attitude.png")

    _, ax = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    for name in ["v_east", "v_north", "v_up"]:
        ax[0].plot(times, column(name), ".", label=name)
    ax[0].set_ylabel("velocity (m/s)")
    ax[0].legend()
    ax[1].plot(times, column("speed"), ".")
    ax[1].set_ylabel("speed (m/s)")
    ax[2].plot(times, column("height_km"), ".")
    ax[2].set_ylabel("height (km)")
    ax[2].tick_params(axis="x", rotation=45)
    show("velocity.png")

    plt.figure(figsize=(10, 5))
    plt.plot(column("lon"), column("lat"), ".")
    plt.xlim(-180, 180)
    plt.ylim(-90, 90)
    plt.xlabel("longitude (deg)")
    plt.ylabel("latitude (deg)")
    plt.title("ground track")
    plt.grid(visible=True)
    show("ground_track.png")


def run():
    fixes, baselines = load_log(LOG1)
    if not fixes:
        sys.exit(f"no good position fixes in {LOG1}")
    truth = {}
    if LOG2:
        # two separate receivers: baseline is antenna 2 position minus antenna 1 position
        fixes2, _ = load_log(LOG2)
        baselines = {}
        for t in fixes.keys() & fixes2.keys():
            std = np.sqrt(fixes[t][2] ** 2 + fixes2[t][2] ** 2)
            baselines[t] = (fixes2[t][0] - fixes[t][0], std)
    elif not baselines:
        print(
            "No second antenna in this log, so using a FAKE one to show the heading solution"
        )
        baselines, truth = fake_baselines(fixes)

    results = solve(fixes, baselines)
    good = [r for r in results if r["good"]]

    print("position fixes:", len(results))
    print("with a baseline:", sum(np.isfinite(r["baseline"]) for r in results))
    print("good attitude:", len(good))
    print(f"average speed: {np.mean([r['speed'] for r in results]):.1f} m/s")
    print(f"average height: {np.mean([r['height_km'] for r in results]):.1f} km")
    if baselines and not good:
        print(
            "No good attitude. Normal position fixes are only good to about a metre, which is too rough"
        )
    if truth and good:
        yaw_error = [r["orbit_yaw"] - truth[r["gps_time"]][0] for r in good]
        pitch_error = [r["orbit_pitch"] - truth[r["gps_time"]][1] for r in good]
        print(
            f"yaw error against fake truth: {np.sqrt(np.mean(np.square(yaw_error))):.2f} deg"
        )
        print(
            f"pitch error against fake truth: {np.sqrt(np.mean(np.square(pitch_error))):.2f} deg"
        )

    with (FOLDER / "attitude_results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print("saved attitude_results.csv")

    plot(results, truth)


if __name__ == "__main__":
    run()
