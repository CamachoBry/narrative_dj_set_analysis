"""
extract_all.py
DJ Narrative Study — Batch Extraction Pipeline

Usage:
    python extract_all.py

Reads sets from SETS list at the top of this file.
For each set, downloads audio and extracts three time series:
    - Energy (RMS dB)
    - Brightness (spectral centroid Hz)
    - Harmonic tension (Camelot steps from tonal home)

Output:
    data/features/all_curves.csv      — all sets, all features, long format
    data/features/set_metadata.csv    — one row per set, summary stats
    data/features/comparison.png      — visual overview of all three curves
    data/extraction_log.csv           — run log with status per set
"""

import os
import time
import subprocess
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import librosa

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────
# SETS
# (id, group, dj, url)
#   id    : short unique ID used for filenames — e.g. "A01"
#   group : "A" (narrative) or "B" (regular)
#   dj    : display name for plots and logs
#   url   : any yt-dlp compatible URL
# ─────────────────────────────────────────────────────────────────

SETS = [
    # GROUP A — NARRATIVE
    # ("A01", "A", "Palms Trax",                           "https://youtu.be/zfAcYG2HE2s?si=nDiK-HpK8ZYeG5OJ"),
    ("A02", "A", "Chaos in the CBD",                     "https://youtu.be/6EfAlXTipZc?si=aqiLCSW0BqO_WcM4"),
    # ("A03", "A", "Kerri Chandler",                       "https://youtu.be/dNWEM5yEWhM?si=zF7Suvhs3OmcipFX"),
    ("A04", "A", "Tornado Wallace and Fantastic Man",    "https://youtu.be/4chpoGBwRMw?si=2bMpMUBjyOZFAW63"),
    ("A05", "A", "Jex Opolis",                           "https://youtu.be/lsu8-14L8Nc?si=Q0thJTXEzDMsMRzF"),
    ("A06", "A", "Ryan Elliot",                          "https://youtu.be/RqEzNN6Gnsw?si=kpJA9SDz_eX0Np8u"),
    ("A07", "A", "Shanti Celeste",                       "https://youtu.be/FrrsTi6M8_Q?si=jkDDvqZjNH4UWwnt"),
    ("A08", "A", "Hunee",                                "https://youtu.be/0RIU0cy6L1I?si=KhEfdffx2NdDBhJj"),
    ("A09", "A", "Jeremy Underground",                   "https://youtu.be/tzKS0ygBm3k?si=l2EYCklvGB9EUkqe"),
    ("A10", "A", "Palms Trax",                           "https://youtu.be/M6Q_YHx4Cf0?si=oYZneu2AC0klrHGQ"),
    ("A11", "A", "MCDE",                                 "https://youtu.be/p6ozF0Y-PzU?si=FDZLVhTuT1ZuBwAQ"),
    ("A12", "A", "Laurent Garnier",                      "https://youtu.be/Bj8425Ma6F8?si=7x5bWSZ9N4x9tcIe"),
    ("A13", "A", "O.Bee",                                "https://youtu.be/GvXuNO0cd0I?si=gpmnqvqwbG1Lb7Ve"),
    ("A14", "A", "Danny Tenaglia",                       "https://youtu.be/Gn1wzUe32FE?si=RapzI85NIR1C---s"),



    # GROUP B — REGULAR
    ("B01", "B", "MAU P",                               "https://youtu.be/0mlnJ7Ic7TM?si=g5Ue2aeUxkUUabXm"),
    ("B02", "B", "Cloonee",                             "https://youtu.be/Ft67qWrgAo8?si=P3my69fYNkhCpKim"),
    ("B03", "B", "Gordo",                               "https://youtu.be/qTRgvyB2Iz0?si=qs1R7_eKZtklYwD9"),
    ("B04", "B", "James Hype",                          "https://youtu.be/6gk4FD1uSCQ?si=tBYCKHcdReZdlkbC"),
    ("B05", "B", "FISHER",                              "https://youtu.be/_bKZIUr9s4g?si=tbVTZCYMePGHqQWD"),
    ("B06", "B", "PAWSA",                               "https://youtu.be/ReuWMY4PKeQ?si=tJXlo_Dm3aKcC_As"),
    ("B07", "B", "Michael Bibi",                        "https://youtu.be/aAtRflJQzcY?si=yShAUthqlDpsnuSP"),
    # ("B08", "B", "Paco Osuna",                        "https://youtu.be/dI4-uIO5j2k?si=2GOYOn6BYazSuRo4"),
    ("B09", "B", "Max Dean B2B SOSA",                   "https://youtu.be/JrVCS4uolyE?si=YYgRDDvOryBChqDh"),
    ("B10", "B", "Max Dean B2B Luke Dean",              "https://youtu.be/rVcHHhYh8NE?si=u0iMZRnN2DbJvc7a"),
    ("B11", "B", "Josh Baker",                          "https://youtu.be/BnkqvBn4OiE?si=wEKZzZJqFXiKaHUA"),


    
    
      ]


# ─────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────

WINDOW_SEC         = 30
SAMPLE_RATE        = 22050
HOP_LENGTH         = 512
TONAL_HOME_MINUTES = 10
AUDIO_DIR          = "data/sets"
FEATURES_DIR       = "data/features"
ALL_CURVES_PATH    = "data/features/all_curves.csv"
METADATA_PATH      = "data/features/set_metadata.csv"
COMPARISON_PATH    = "data/features/comparison.png"
LOG_PATH           = "data/extraction_log.csv"

# Colors — Group A: reds, Group B: greens
GROUP_COLORS = {
    "A": ["#8B3A3A", "#B05252", "#C97070", "#D99090", "#E8B0B0"],
    "B": ["#3A6B3A", "#527B52", "#709070", "#90A890", "#B0C8B0"],
}


# ─────────────────────────────────────────────────────────────────
# CAMELOT WHEEL
# ─────────────────────────────────────────────────────────────────

CAMELOT = {
    (0,  True):  1,  (7,  True):  2,  (2,  True):  3,
    (9,  True):  4,  (4,  True):  5,  (11, True):  6,
    (6,  True):  7,  (1,  True):  8,  (8,  True):  9,
    (3,  True):  10, (10, True):  11, (5,  True):  12,
    (0,  False): 1,  (7,  False): 2,  (2,  False): 3,
    (9,  False): 4,  (4,  False): 5,  (11, False): 6,
    (6,  False): 7,  (1,  False): 8,  (8,  False): 9,
    (3,  False): 10, (10, False): 11, (5,  False): 12,
}


# ─────────────────────────────────────────────────────────────────
# DOWNLOAD
# ─────────────────────────────────────────────────────────────────

def download(set_id: str, url: str) -> str | None:
    out_path = os.path.join(AUDIO_DIR, f"{set_id}.mp3")

    if os.path.exists(out_path):
        size_mb = os.path.getsize(out_path) / 1e6
        print(f"  ✓ Already downloaded ({size_mb:.0f} MB) — skipping")
        return out_path

    print(f"  Downloading...")
    cmd = [
        "yt-dlp",
        "--extract-audio",
        "--audio-format", "mp3",
        "--audio-quality", "128K",
        "--output", os.path.join(AUDIO_DIR, f"{set_id}.%(ext)s"),
        "--no-playlist",
        "--quiet",
        "--no-warnings",
        url,
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode == 0 and os.path.exists(out_path):
        size_mb = os.path.getsize(out_path) / 1e6
        print(f"  ✓ Downloaded ({size_mb:.0f} MB)")
        return out_path
    else:
        print(f"  ✗ Failed: {result.stderr[:200]}")
        return None


# ─────────────────────────────────────────────────────────────────
# EXTRACTION FUNCTIONS
# Each returns a numpy array — one value per 30-second window
# ─────────────────────────────────────────────────────────────────

def load_audio(audio_path: str) -> tuple:
    print(f"  Loading audio...")
    y, sr = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
    print(f"  Duration: {len(y)/sr/60:.1f} min")
    return y, sr


def extract_energy(y: np.ndarray, sr: int) -> np.ndarray:
    """RMS energy in dB — measures intensity."""
    rms_frames = librosa.feature.rms(y=y, hop_length=HOP_LENGTH)[0]
    frames_per_window = int(WINDOW_SEC * sr / HOP_LENGTH)
    n_windows = len(rms_frames) // frames_per_window

    values = []
    for i in range(n_windows):
        start    = i * frames_per_window
        mean_rms = float(np.mean(rms_frames[start : start + frames_per_window]))
        values.append(float(20 * np.log10(max(mean_rms, 1e-10))))
    return np.array(values)


def extract_brightness(y: np.ndarray, sr: int) -> np.ndarray:
    """Spectral centroid in Hz — measures timbral brightness."""
    centroid_frames = librosa.feature.spectral_centroid(
        y=y, sr=sr, hop_length=HOP_LENGTH
    )[0]
    frames_per_window = int(WINDOW_SEC * sr / HOP_LENGTH)
    n_windows = len(centroid_frames) // frames_per_window

    values = []
    for i in range(n_windows):
        start = i * frames_per_window
        values.append(float(np.mean(centroid_frames[start : start + frames_per_window])))
    return np.array(values)


def detect_key(chroma_window: np.ndarray) -> tuple:
    major_profile = np.array([6.35, 2.23, 3.48, 2.33, 4.38,
                               4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    minor_profile = np.array([6.33, 2.68, 3.52, 5.38, 2.60,
                               3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    mean_chroma = np.mean(chroma_window, axis=1)
    best_score, best_key, best_major = -np.inf, 0, True

    for key in range(12):
        for profile, is_major in [(major_profile, True), (minor_profile, False)]:
            score = np.corrcoef(mean_chroma, np.roll(profile, key))[0, 1]
            if score > best_score:
                best_score, best_key, best_major = score, key, is_major
    return best_key, best_major


def camelot_distance(a: int, b: int) -> int:
    diff = abs(a - b)
    return min(diff, 12 - diff)


def extract_harmonic_tension(y: np.ndarray, sr: int) -> tuple:
    """Camelot steps from tonal home — 0=home, 6=max tension."""
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=HOP_LENGTH)
    frames_per_window = int(WINDOW_SEC * sr / HOP_LENGTH)
    n_windows = chroma.shape[1] // frames_per_window

    home_n = int(TONAL_HOME_MINUTES * 60 / WINDOW_SEC)
    home_keys = []
    for i in range(min(home_n, n_windows)):
        start = i * frames_per_window
        key, is_major = detect_key(chroma[:, start : start + frames_per_window])
        home_keys.append(CAMELOT.get((key, is_major), 1))
    home_camelot = Counter(home_keys).most_common(1)[0][0]
    print(f"  Tonal home: Camelot {home_camelot}")

    values = []
    for i in range(n_windows):
        start = i * frames_per_window
        key, is_major = detect_key(chroma[:, start : start + frames_per_window])
        camelot_pos   = CAMELOT.get((key, is_major), home_camelot)
        values.append(camelot_distance(home_camelot, camelot_pos))
    return np.array(values), home_camelot


# ─────────────────────────────────────────────────────────────────
# ASSEMBLE INTO LONG FORMAT
# ─────────────────────────────────────────────────────────────────

def build_set_df(set_id, group, dj, energy, brightness, tension):
    """
    Combine three arrays into one long-format DataFrame.
    One row per 30-second window. Three feature columns.
    Z-scores are added later across all sets together.
    """
    n = min(len(energy), len(brightness), len(tension))
    return pd.DataFrame({
        "set_id":        set_id,
        "group":         group,
        "dj":            dj,
        "window_index":  np.arange(n),
        "time_min":      [round(i * WINDOW_SEC / 60, 3) for i in range(n)],
        "energy_db":     energy[:n],
        "brightness_hz": brightness[:n],
        "tension_steps": tension[:n],
    })


# ─────────────────────────────────────────────────────────────────
# SAVE / LOAD all_curves.csv
# ─────────────────────────────────────────────────────────────────

def load_all_curves():
    if os.path.exists(ALL_CURVES_PATH):
        return pd.read_csv(ALL_CURVES_PATH)
    return None


def save_all_curves(new_df: pd.DataFrame) -> None:
    """
    Upsert new_df into all_curves.csv.
    Replaces rows for any set_id in new_df; preserves all others.
    Then recomputes z-scores across the full combined dataset.

    Z-scores normalize each feature to mean=0, std=1 across every
    window of every set. This lets you compare curve SHAPES across
    sets that differ in absolute energy or brightness level.
    Raw values (energy_db, brightness_hz, tension_steps) are always
    preserved — z-scores are additional columns, not replacements.
    """
    existing = load_all_curves()
    if existing is not None:
        keep = existing[~existing["set_id"].isin(new_df["set_id"].unique())]
        combined = pd.concat([keep, new_df], ignore_index=True)
    else:
        combined = new_df.copy()

    combined = combined.sort_values(["group", "set_id", "window_index"]).reset_index(drop=True)

    # Recompute z-scores across entire corpus every time a set is added
    for raw_col, z_col in [
        ("energy_db",     "energy_z"),
        ("brightness_hz", "brightness_z"),
        ("tension_steps", "tension_z"),
    ]:
        mu  = combined[raw_col].mean()
        std = combined[raw_col].std()
        combined[z_col] = (combined[raw_col] - mu) / (std if std > 0 else 1.0)

    combined.to_csv(ALL_CURVES_PATH, index=False)
    n_sets = combined["set_id"].nunique()
    print(f"  ✓ all_curves.csv — {n_sets} sets, {len(combined):,} rows")


# ─────────────────────────────────────────────────────────────────
# METADATA
# ─────────────────────────────────────────────────────────────────

def save_metadata() -> None:
    """One row per set — summary statistics for corpus-level analysis."""
    if not os.path.exists(ALL_CURVES_PATH):
        return

    df   = pd.read_csv(ALL_CURVES_PATH)
    rows = []

    for set_id, gdf in df.groupby("set_id"):
        rows.append({
            "set_id":          set_id,
            "group":           gdf["group"].iloc[0],
            "dj":              gdf["dj"].iloc[0],
            "n_windows":       len(gdf),
            "duration_min":    round(gdf["time_min"].max(), 1),
            "mean_energy_db":  round(gdf["energy_db"].mean(), 2),
            "std_energy_db":   round(gdf["energy_db"].std(), 2),
            "mean_brightness": round(gdf["brightness_hz"].mean(), 1),
            "std_brightness":  round(gdf["brightness_hz"].std(), 1),
            "mean_tension":    round(gdf["tension_steps"].mean(), 2),
            "std_tension":     round(gdf["tension_steps"].std(), 2),
        })

    meta = (pd.DataFrame(rows)
            .sort_values(["group", "set_id"])
            .reset_index(drop=True))
    meta.to_csv(METADATA_PATH, index=False)
    print(f"  ✓ set_metadata.csv saved")
    print(meta[["set_id", "group", "dj", "duration_min",
                "mean_energy_db", "mean_brightness", "mean_tension"]]
          .to_string(index=False))


# ─────────────────────────────────────────────────────────────────
# COMPARISON PLOT
# ─────────────────────────────────────────────────────────────────

def build_comparison_plot() -> None:
    """
    Three-panel plot: energy / brightness / tension.
    All sets overlaid in each panel. Z-scored so shapes are comparable.
    Group A = reds, Group B = greens.
    Legend only on top panel to avoid clutter.
    """
    if not os.path.exists(ALL_CURVES_PATH):
        print("  ⚠️  No data yet — skipping comparison plot")
        return

    df   = pd.read_csv(ALL_CURVES_PATH)
    sets = (df.groupby(["set_id", "group", "dj"])
              .size()
              .reset_index()[["set_id", "group", "dj"]]
              .sort_values(["group", "set_id"])
              .reset_index(drop=True))

    # Assign colors within each group
    group_counters = {"A": 0, "B": 0}
    color_map = {}
    for _, row in sets.iterrows():
        g   = row["group"]
        idx = group_counters[g] % len(GROUP_COLORS[g])
        color_map[row["set_id"]] = GROUP_COLORS[g][idx]
        group_counters[g] += 1

    features = [
        ("energy_z",     "Energy (intensity)"),
        ("brightness_z", "Brightness (timbral)"),
        ("tension_z",    "Harmonic Tension (Camelot distance)"),
    ]

    fig = plt.figure(figsize=(16, 10), facecolor="#0f0f0f")
    gs  = gridspec.GridSpec(3, 1, hspace=0.5, figure=fig)
    fig.suptitle(
        "All Sets — Three Curves  |  Z-scored for shape comparison\n"
        "Red = Group A (narrative)   Green = Group B (regular)",
        fontsize=12, fontweight="bold", color="#e8e0d4", y=0.98
    )

    for panel_idx, (col, title) in enumerate(features):
        ax = fig.add_subplot(gs[panel_idx])
        ax.set_facecolor("#111111")

        for _, row in sets.iterrows():
            sid   = row["set_id"]
            sdata = df[df["set_id"] == sid]
            ax.plot(
                sdata["time_min"],
                sdata[col],
                color=color_map[sid],
                linewidth=1.4,
                alpha=0.85,
                label=f"{sid}  {row['dj']}",
            )

        ax.axhline(0, color="#ffffff", alpha=0.06, linewidth=0.8)
        ax.set_title(title, fontsize=10, fontweight="bold",
                     color="#e8e0d4", pad=6)
        ax.set_ylabel("Z-score", fontsize=9, color="#888")
        ax.tick_params(colors="#555")
        ax.grid(alpha=0.1, color="#ffffff")
        for spine in ax.spines.values():
            spine.set_edgecolor("#2a2a2a")

        if panel_idx == 0:
            legend = ax.legend(
                loc="upper right", fontsize=7.5,
                framealpha=0.2, ncol=2,
                labelcolor="#cccccc",
                facecolor="#1a1a1a",
                edgecolor="#333333",
            )

        if panel_idx == len(features) - 1:
            ax.set_xlabel("Time (minutes)", fontsize=9, color="#888")

    plt.savefig(COMPARISON_PATH, dpi=150, bbox_inches="tight",
                facecolor="#0f0f0f")
    plt.close()
    print(f"  ✓ Comparison plot → {COMPARISON_PATH}")


# ─────────────────────────────────────────────────────────────────
# PIPELINE — one set end to end
# ─────────────────────────────────────────────────────────────────

def process_set(set_id, group, dj, url) -> dict:
    print(f"\n{'='*55}")
    print(f"  {set_id} | Group {group} | {dj}")
    print(f"{'='*55}")

    log = {"set_id": set_id, "group": group, "dj": dj,
           "status": "pending", "n_windows": None,
           "duration_min": None, "error": None}

    t0 = time.time()

    # Skip if already in all_curves.csv
    existing = load_all_curves()
    if existing is not None and set_id in existing["set_id"].values:
        n = len(existing[existing["set_id"] == set_id])
        print(f"  ✓ Already extracted ({n} windows) — skipping")
        log.update({"status": "already_done", "n_windows": n})
        return log

    # Download
    audio_path = download(set_id, url)
    if audio_path is None:
        log["status"] = "failed_download"
        return log

    # Load
    try:
        y, sr = load_audio(audio_path)
    except Exception as e:
        print(f"  ✗ Load failed: {e}")
        log.update({"status": "failed_load", "error": str(e)})
        return log

    # Extract
    try:
        print("  Extracting energy...")
        energy = extract_energy(y, sr)

        print("  Extracting brightness...")
        brightness = extract_brightness(y, sr)

        print("  Extracting harmonic tension...")
        tension, home_camelot = extract_harmonic_tension(y, sr)

    except Exception as e:
        print(f"  ✗ Extraction failed: {e}")
        log.update({"status": "failed_extraction", "error": str(e)})
        return log

    # Assemble and save
    set_df = build_set_df(set_id, group, dj, energy, brightness, tension)
    save_all_curves(set_df)

    n   = len(set_df)
    dur = round(n * WINDOW_SEC / 60, 1)
    log.update({
        "status": "success", "n_windows": n,
        "duration_min": dur, "elapsed_sec": round(time.time() - t0),
        "home_camelot": home_camelot,
    })
    print(f"  ✓ Done in {time.time() - t0:.0f}s")
    return log


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────

def main():
    os.makedirs(AUDIO_DIR, exist_ok=True)
    os.makedirs(FEATURES_DIR, exist_ok=True)

    print("DJ Narrative Study — Batch Extraction")
    print(f"Sets: {len(SETS)} | Window: {WINDOW_SEC}s | SR: {SAMPLE_RATE}")

    logs = []
    for set_id, group, dj, url in SETS:
        log = process_set(set_id, group, dj, url)
        logs.append(log)

    print(f"\n{'='*55}")
    print("  Post-processing")
    print(f"{'='*55}")
    save_metadata()
    build_comparison_plot()

    log_df = pd.DataFrame(logs)
    log_df.to_csv(LOG_PATH, index=False)

    success = log_df[log_df["status"].isin(["success", "already_done"])]
    failed  = log_df[~log_df["status"].isin(["success", "already_done"])]

    print(f"\n{'='*55}")
    print("  DONE")
    print(f"{'='*55}")
    print(log_df[["set_id", "group", "dj", "status", "n_windows", "duration_min"]]
          .to_string(index=False))
    print(f"\n✓ {len(success)}/{len(SETS)} successful")
    if len(failed):
        print(f"✗ {len(failed)}/{len(SETS)} failed")
        print(failed[["set_id", "status", "error"]].to_string(index=False))
    print(f"\nOutputs → data/features/")


if __name__ == "__main__":
    main()
