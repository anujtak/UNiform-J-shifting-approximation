import numpy as np
import os

# ================= USER INPUT ================= #

# Explicitly calculated J values (must exist as files)
J_calculated = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]

# Temperature-dependent B(T) for each interval
# These MUST come from uniform J-shifting (Eq. 13)
# Format: (J_start, J_end): B_value
B_T = {
    (0, 10):   8.41976468e-05,
    (10, 20):  8.72812117e-05,
    (20, 30):  8.71580508e-05,
    (30, 40):  8.66315753e-05,
    (40, 50):  8.72186076e-05,
    (50, 60):  8.87499935e-05,
    (60, 70):  9.03229229e-05,
    (70, 80):  9.23417557e-05,
    (80, 90):  9.48006792e-05,
    (90, 100): 9.70835230e-05,
    (100, 110):9.83567820e-05,
    (110, 120):9.96213220e-05
}

output_dir = "intermediate_J"
os.makedirs(output_dir, exist_ok=True)

# =================================================


def load_probability(J):
    """Load E, P(E) for a given J."""
    fname = f"v00j00J{J:03}.dat"
    data = np.loadtxt(fname)
    return data[:, 0], data[:, 1]


def generate_shifted_probability(E, Pref, B, J, Jref):
    """
    Standard J-shifting using uniform-derived B(T).
    """
    delta_E = B * (J*(J+1) - Jref*(Jref+1))
    return np.interp(E - delta_E, E, Pref, left=0.0, right=0.0)


# ================= MAIN LOOP ================= #

for (J_start, J_end), B in B_T.items():

    print(f"Processing interval J = {J_start} → {J_end} with B(T) = {B:.3e}")

    # Load reference probability (lower J)
    E_ref, P_ref = load_probability(J_start)

    for J in range(J_start + 1, J_end):

        P_J = generate_shifted_probability(
            E=E_ref,
            Pref=P_ref,
            B=B,
            J=J,
            Jref=J_start
        )

        out_file = os.path.join(output_dir, f"v00j00J{J:03}.dat")

        with open(out_file, "w") as f:
            for e, p in zip(E_ref, P_J):
                f.write(f"{e:.6f}  {p:.8e}\n")

        print(f"  ✔ Generated J = {J}")

print("\nAll intermediate J probabilities generated correctly.")

