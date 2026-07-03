from plotter import load_psi, compute_velocity
import argparse
import numpy as np
import pandas as pd


def diff_table(single, double) -> pd.DataFrame:
    """
    Build the reduced-minus-reference difference table for a matched pair of
    psi fields ("single" is any reduced precision — single or half — and
    "double" the double-precision reference). Accepts loaded arrays or paths
    to psi files.

    Returns a DataFrame with columns x, y, d_psi, d_u_x, d_u_y where (x, y) are
    integer grid coordinates with (0, 0) at the bottom left, and the d_* values
    are reduced minus reference for the streamfunction and the two velocity
    components.
    """
    a = single if isinstance(single, np.ndarray) else load_psi(single)   # reduced, [y, x]
    b = double if isinstance(double, np.ndarray) else load_psi(double)   # reference, [y, x]
    if a.shape != b.shape:
        raise ValueError(f"grids must match; got {a.shape} and {b.shape}")

    ua, va = compute_velocity(a)
    ub, vb = compute_velocity(b)

    n, m = a.shape                       # (ny, nx)
    X, Y = np.meshgrid(np.arange(m), np.arange(n))   # (0,0) bottom left

    return pd.DataFrame({
        "x": X.ravel(),
        "y": Y.ravel(),
        "d_psi": (a - b).ravel(),        # single - double
        "d_u_x": (ua - ub).ravel(),
        "d_u_y": (va - vb).ravel(),
    })


def write_diff(single, double, out="diff.dat", float_format="%.16e") -> str:
    """Compute the single-double diff table and write it to `out`. Returns out."""
    diff_table(single, double).to_csv(out, index=False, float_format=float_format)
    return out


def main():
    parser = argparse.ArgumentParser(
        description="Save the reduced (single/half) minus double difference "
                    "field as a CSV table.")
    parser.add_argument("single", help="reduced-precision (single or half) psi file")
    parser.add_argument("double", help="double-precision reference psi file")
    parser.add_argument("--out", default="diff.dat",
                        help="output data file (default: diff.dat)")
    args = parser.parse_args()

    out = write_diff(args.single, args.double, out=args.out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
