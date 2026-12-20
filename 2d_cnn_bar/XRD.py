import os
import pandas as pd
import matplotlib.pyplot as plt
from pymatgen.core import Structure
from pymatgen.analysis.diffraction.xrd import XRDCalculator

# set the directory containing the CIF files
cif_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "CIF")  # replace with the path to your CIF folder

# get all CIF files in the directory
cif_paths = [os.path.join(cif_dir, f) for f in os.listdir(cif_dir) if f.endswith('.cif')]

# output path
output_dir = "xrd_outputs"  # output directory
os.makedirs(output_dir, exist_ok=True)

# XRD calculator
xrd_calc = XRDCalculator(wavelength="CuKa")

# first pass: determine the minimum and maximum 2theta
for cif_path in cif_paths:
    # load the CIF files
    structure = Structure.from_file(cif_path)

    # generate the XRD patterns
    xrd_pattern = xrd_calc.get_pattern(structure)

    # extract the data
    two_theta = xrd_pattern.x  # 2theta values

# XRD calculator
xrd_calc = XRDCalculator(wavelength="CuKa")

# loop over every CIF file
for cif_path in cif_paths:
    # load the CIF files
    structure = Structure.from_file(cif_path)

    # generate the XRD patterns
    xrd_pattern = xrd_calc.get_pattern(structure)

    # extract the data
    two_theta = xrd_pattern.x  # 2theta values
    intensities = xrd_pattern.y  # intensities
    x_range = 90  # fixed 2theta range [0, 90]
    image_size = 30  # image size in pixels
    pixel_per_degree = image_size / x_range  # pixels per degree 2theta
    bar_width = 1 / pixel_per_degree  # width of each bar in pixels
    # image size (30x30 pixels)
    plt.figure(figsize=(image_size/300, image_size/300), dpi=300)  # 30x30 pixel output at 300 dpi
    plt.bar(two_theta, intensities, width=bar_width, align="center", color='black')  # bar width in pixels



    # remove all unnecessary elements

    plt.xlim(0, 90)  # fix the x-range to 0-90
    plt.axis('off')  # hide the axes
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)  # adjust margins to avoid clipping

    # save the image
    plt.savefig(os.path.join(output_dir, f"{os.path.splitext(os.path.basename(cif_path))[0]}.png"), dpi=300, bbox_inches='tight', pad_inches=0)
    plt.close()

    # export as a CSV file
    df = pd.DataFrame({'2theta ( deg)': two_theta, 'Intensity (a.u.)': intensities})
    df.to_csv(os.path.join(output_dir, f"{os.path.basename(cif_path)}_xrd.csv"), index=False)

print(f"XRD patterns and CSV files saved to {output_dir}.")
