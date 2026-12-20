import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pymatgen.core import Structure
from pymatgen.analysis.diffraction.xrd import XRDCalculator

# =========================
# 1. parameter settings
# =========================
cif_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "CIF")   # CIF folder
output_root = r"xrd_outputs_8192"

# store images and CSVs in separate folders
image_dir = os.path.join(output_root, "images")
csv_dir = os.path.join(output_root, "csv")
peak_dir = os.path.join(output_root, "peaks")

os.makedirs(image_dir, exist_ok=True)
os.makedirs(csv_dir, exist_ok=True)
os.makedirs(peak_dir, exist_ok=True)

# XRD vector settings
two_theta_min = 5.0
two_theta_max = 86.91
vector_length = 8192

# common 2theta grid
two_theta_grid = np.linspace(two_theta_min, two_theta_max, vector_length)

# X-ray wavelength
xrd_calc = XRDCalculator(wavelength="CuKa")

# peak-profile parameters
peak_fwhm = 0.15  # degree
sigma = peak_fwhm / (2 * np.sqrt(2 * np.log(2)))  # Gaussian sigma

# background parameters
background_scale = 5.0
random_seed = 42
rng = np.random.default_rng(random_seed)

# whether to normalise to 100
normalize_to_100 = True

# image size
fig_width = 10.24
fig_height = 5.12
fig_dpi = 100

# supported CIF files
cif_paths = sorted([
    os.path.join(cif_dir, f)
    for f in os.listdir(cif_dir)
    if f.lower().endswith(".cif")
])

if not cif_paths:
    raise FileNotFoundError(f"No CIF files found in directory {cif_dir}.")

# =========================
# 2. helper functions
# =========================
def gaussian_profile(x, center, intensity, sigma):
    """Gaussian peak profile"""
    return intensity * np.exp(-0.5 * ((x - center) / sigma) ** 2)


def random_background(x, rng, scale=0.0):
    """
    Random sixth-order polynomial background
    First normalise x to [-1, 1] to avoid numerical blow-up of high-order terms
    """
    x_norm = 2 * (x - x.min()) / (x.max() - x.min()) - 1

    coeffs = rng.uniform(-1.0, 1.0, size=7)
    decay = np.array([1.0, 0.8, 0.5, 0.25, 0.12, 0.06, 0.03])
    coeffs = coeffs * decay

    # np.polyval expects the highest-order term first
    bg = np.polyval(coeffs[::-1], x_norm)

    # shift to non-negative
    bg = bg - bg.min()

    # rescale
    if bg.max() > 0:
        bg = bg / bg.max() * scale

    return bg


def simulate_continuous_xrd(structure, xrd_calc, grid, sigma, rng, background_scale=0.0):
    """
    Generate a continuous XRD pattern from a structure:
    1) discrete peaks from pymatgen
    2) Gaussian broadening on a common grid
    3) add a random sixth-order polynomial background
    """
    pattern = xrd_calc.get_pattern(
        structure,
        two_theta_range=(grid.min(), grid.max())
    )

    peak_positions = np.array(pattern.x)
    peak_intensities = np.array(pattern.y)

    y = np.zeros_like(grid, dtype=float)

    for pos, inten in zip(peak_positions, peak_intensities):
        y += gaussian_profile(grid, pos, inten, sigma)

    bg = random_background(grid, rng, scale=background_scale)
    y = y + bg

    y = np.clip(y, a_min=0, a_max=None)

    if normalize_to_100 and y.max() > 0:
        y = y / y.max() * 100.0

    return grid, y, peak_positions, peak_intensities


def save_xrd_image(x, y, save_path, x_min, x_max, width=10, height=4, dpi=300):
    """
    Save a black-on-white image with no axes, title or frame
    suitable as model input
    """
    fig = plt.figure(figsize=(width, height), dpi=dpi, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="white")  # the canvas fills the figure

    ax.plot(x, y, color="black", linewidth=1.0)
    ax.set_xlim(x_min, x_max)

    # fix the y-range so that all samples are plotted consistently
    y_max = max(100, np.max(y) * 1.02)
    ax.set_ylim(0, y_max)

    ax.set_axis_off()

    fig.savefig(
        save_path,
        dpi=dpi,
        facecolor="white",
        edgecolor="white",
        pad_inches=0
    )
    plt.close(fig)


# =========================
# 3. main loop
# =========================
all_vectors = []

for cif_path in cif_paths:
    base_name = os.path.splitext(os.path.basename(cif_path))[0]
    print(f"Processing: {base_name}")

    try:
        structure = Structure.from_file(cif_path)

        x, y, peak_x, peak_y = simulate_continuous_xrd(
            structure=structure,
            xrd_calc=xrd_calc,
            grid=two_theta_grid,
            sigma=sigma,
            rng=rng,
            background_scale=background_scale
        )

        # -------------------------
        # save the continuous spectrum as CSV
        # -------------------------
        df = pd.DataFrame({
            "2theta": x,
            "intensity": y
        })
        df.to_csv(
            os.path.join(csv_dir, f"{base_name}_xrd.csv"),
            index=False
        )

        # -------------------------
        # save the peak list as CSV (optional)
        # -------------------------
        peak_df = pd.DataFrame({
            "peak_2theta": peak_x,
            "peak_intensity": peak_y
        })
        peak_df.to_csv(
            os.path.join(peak_dir, f"{base_name}_peaks.csv"),
            index=False
        )

        # -------------------------
        # save a black-on-white image
        # -------------------------
        save_xrd_image(
            x=x,
            y=y,
            save_path=os.path.join(image_dir, f"{base_name}.png"),
            x_min=two_theta_min,
            x_max=two_theta_max,
            width=fig_width,
            height=fig_height,
            dpi=fig_dpi
        )

        # -------------------------
        # assemble a fixed-length vector
        # -------------------------
        row = {"material_id": base_name}
        for i, val in enumerate(y):
            row[f"xrd_{i}"] = val
        all_vectors.append(row)

    except Exception as e:
        print(f"[skipped] failed to process {base_name}: {e}")

# =========================
# 4. save the all-vector table
# =========================
if all_vectors:
    all_df = pd.DataFrame(all_vectors)
    all_df.to_csv(
        os.path.join(output_root, "all_xrd_vectors.csv"),
        index=False
    )
    print(f"\nDone; processed {len(all_vectors)} samples in total.")
    print(f"Images saved to: {image_dir}")
    print(f"Continuous-spectrum CSVs saved to: {csv_dir}")
    print(f"Peak-list CSVs saved to: {peak_dir}")
    print(f"All-vector table saved to: {os.path.join(output_root, 'all_xrd_vectors.csv')}")
else:
    print("No XRD data were generated successfully.")