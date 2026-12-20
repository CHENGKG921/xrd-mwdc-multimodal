from pymatgen.core.composition import Composition
import numpy as np

# Element list of the ICSD and MP datasets (assumed to be 100 elements; extend from your own data source)
elements_list = [
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y",
    "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm",
    "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl",
    "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md",
    "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og"
]

# example formula list
formulas = ["Fe2O3", "SiO2", "Al2O3", "NaCl", "CaCO3"]


def generate_composition_vector(formula, element_list):
    comp = Composition(formula)
    total_atoms = sum(comp.values())  # total number of atoms
    vector = np.zeros(len(element_list))  # all-zero vector of length len(element_list)

    for i, element in enumerate(element_list):
        if element in comp:  # if the element appears in the compound
            vector[i] = comp[element] / total_atoms  # normalised element fraction

    return vector


# generate the composition vectors of all compounds
composition_vectors = np.array([generate_composition_vector(formula, elements_list) for formula in formulas])

# output results (can be saved as CSV or processed further)
import pandas as pd

composition_df = pd.DataFrame(composition_vectors, columns=elements_list)
print(composition_df)

# optional: export as a CSV file
composition_df.to_csv("composition_vectors.csv", index=False)
