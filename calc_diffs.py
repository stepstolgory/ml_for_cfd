from plotter import load_psi, compute_velocity
import argparse
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(
        description="Save the single minus double difference field as a CSV table.")
    parser.add_argument("single", help="single-precision psi file")
    parser.add_argument("double", help="double-precision psi file")
    parser.add_argument("--out", default="diff.dat",
                        help="output data file (default: diff.dat)")
    args = parser.parse_args()

    a = load_psi(args.single)            # single, [y, x]
    b = load_psi(args.double)            # double, [y, x]
    if a.shape != b.shape:
        raise ValueError(f"grids must match; got {a.shape} and {b.shape}")

    ua, va = compute_velocity(a)
    ub, vb = compute_velocity(b)

    n, m = a.shape                       # (ny, nx)
    X, Y = np.meshgrid(np.arange(m), np.arange(n))   # (0,0) bottom left

    table = pd.DataFrame({
        "x": X.ravel(),
        "y": Y.ravel(),
        "d_psi": (a - b).ravel(),        # single - double
        "d_u_x": (ua - ub).ravel(),
        "d_u_y": (va - vb).ravel(),
    })
    table.to_csv(args.out, index=False, float_format="%.16e")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()