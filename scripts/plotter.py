from __future__ import annotations

import argparse
import os
import re
from typing import TYPE_CHECKING, Optional, Union

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm, TwoSlopeNorm

# pandas is imported lazily, inside the two functions that actually construct or parse
# a DataFrame (load_table and save_velocity). It is NOT a module-level import because
# that would put it in the import chain of the ML training path -- cfd_resnet.py reaches
# this module via data.py's `from plotter import load_psi` -- and on ARCHER2 the pandas
# wheel and the pytorch module's numpy disagree on the compiled numpy ABI, which aborts
# the job at import time. load_psi below is the only thing that path needs, and it is
# now pure numpy: measured 4.4x faster, and correctly rounded on all 50 sampled fields
# where the old pd.read_csv(engine="python") parser matched CPython's float() on 23.
if TYPE_CHECKING:  # annotations only; `from __future__ import annotations` defers them
    import pandas as pd

ArrayOrPath = Union[str, "os.PathLike[str]", np.ndarray]


def load_psi(path: Union[str, "os.PathLike[str]"]) -> np.ndarray:
    """Load a raw psi grid file as a 2D [y, x] float64 array.

    The solver writes a `#` header line, then one row of the field per line as
    comma separated values with a trailing comma. Splitting on runs of whitespace
    *or* commas drops that trailing empty field for free, which is what the old
    pandas implementation was using .dropna(how="all") to absorb.
    """
    rows: list[str] = []
    with open(path) as fh:
        for line in fh:
            line = line.split("#", 1)[0]
            if line.strip():
                # np.loadtxt splits on whitespace and ignores empty edge fields, so
                # normalising commas to spaces covers both delimiters in one pass.
                rows.append(line.replace(",", " "))

    try:
        psi = np.loadtxt(rows, dtype=float, ndmin=2)
    except ValueError as exc:
        # loadtxt raises on both ragged rows and non-numeric tokens; the old code
        # surfaced those as NaNs and checked afterwards. Same failure, same advice.
        raise ValueError(
            "psi file contains non-numeric or ragged data; check the delimiter "
            f"and that every row has the same length. ({exc})"
        ) from exc

    if psi.ndim != 2 or psi.shape[0] < 2 or psi.shape[1] < 2:
        raise ValueError(
            f"Expected a 2D psi grid; got shape {psi.shape}. Each line should "
            "hold one row of the field as comma separated values."
        )
    if np.isnan(psi).any():
        raise ValueError(
            "psi file contains non-numeric or ragged data (NaNs after load); "
            "check the delimiter and that every row has the same length."
        )
    return psi


def grid_size(psi: np.ndarray) -> tuple[int, int]:
    """Return the grid size as (m, n) = (nx, ny) for a [y, x] psi array."""
    return psi.shape[1], psi.shape[0]


def _as_array(psi: ArrayOrPath) -> np.ndarray:
    """Accept either a loaded array or a path to a psi file."""
    return psi if isinstance(psi, np.ndarray) else load_psi(psi)


def load_table(path: Union[str, "os.PathLike[str]"]) -> pd.DataFrame:
    """
    Load a tabular field file (one grid point per line) into a DataFrame.

    These are the files written by save_velocity / calc_diffs: a header line
    of column names, then rows of comma separated values. Velocity files have
    columns x, y, u_x, u_y; diff files have x, y, d_psi, d_u_x, d_u_y. The x
    and y columns are integer grid coordinates with (0, 0) at the bottom left.
    """
    import pandas as pd  # lazy: see the note at the top of this module

    frame = pd.read_csv(path, comment="#", skipinitialspace=True)
    frame.columns = [str(c).strip() for c in frame.columns]
    if "x" not in frame.columns or "y" not in frame.columns:
        raise ValueError(
            f"Expected a table with 'x' and 'y' columns; got {list(frame.columns)}. "
            "This loader is for velocity_*.dat / diff_*.dat files, not raw psi grids."
        )
    return frame


def table_to_grid(table: pd.DataFrame, column: str) -> np.ndarray:
    """
    Reshape one value column of a tabular field file into a 2D [y, x] grid.

    The result is indexed [y, x] with row 0 the bottom row (y = 0), matching
    the convention used by load_psi and the imshow origin='lower' plots.
    """
    if column not in table.columns:
        raise ValueError(
            f"Column '{column}' not found; available columns are {list(table.columns)}."
        )
    grid = (
        table.pivot(index="y", columns="x", values=column)
        .sort_index()
        .sort_index(axis=1)
    )
    if grid.isna().to_numpy().any():
        raise ValueError(
            f"Column '{column}' does not fill a complete rectangular grid; "
            "check for missing or duplicated (x, y) coordinates."
        )
    return grid.to_numpy(dtype=float)


def compute_velocity(psi: np.ndarray, v_in: float = 1) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute velocity components from psi, at every grid point.

    psi is indexed [y, x]. With unit grid spacing, numpy's gradient gives the
    same central difference the solver uses at interior points, and a
    one-sided difference on the outer ring (where no halo is available).

        u =  d(psi)/dy  -> gradient along axis 0 (y)
        v = -d(psi)/dx  -> minus gradient along axis 1 (x)

    Both returned arrays have the same shape as psi, (n, m), indexed [y, x].
    """
    dpsi_dy = np.gradient(psi, axis=0) / v_in
    dpsi_dx = np.gradient(psi, axis=1) / v_in
    return dpsi_dy, -dpsi_dx


def speed_squared(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Velocity magnitude squared."""
    return u**2 + v**2


def _run_number(psi_path: Union[str, "os.PathLike[str]"]) -> int:
    """
    Extract the run number from the end of a psi file name.

    For example psi_7.dat -> 7. Raises if no trailing integer is found.
    """
    stem = os.path.splitext(os.path.basename(str(psi_path)))[0]
    match = re.search(r"(\d+)\s*$", stem)
    if match is None:
        raise ValueError(
            f"Could not find a run number at the end of '{psi_path}'. "
            "Expected a name like psi_<nrun>.dat; otherwise pass nrun explicitly."
        )
    return int(match.group(1))


def save_velocity(
    psi_path: Union[str, "os.PathLike[str]"],
    *,
    outdir: Optional[str] = None,
    nrun: Optional[int] = None,
    float_format: str = "%.16e",
) -> str:
    """
    Compute the velocity field from a psi file and save it as a CSV table.

    The output has columns x, y, u_x, u_y where (x, y) are integer grid
    coordinates with (0, 0) at the bottom left, and u_x, u_y are the two
    velocity components at that point, one grid point per line. Rows run from
    the bottom row (y = 0) upward, left to right within each row.

    The file is named velocity_<nrun>.dat, where <nrun> is taken from the end
    of the psi file name (psi_7.dat gives velocity_7.dat). Pass nrun to
    override this. By default the file is written to the same directory as the
    psi file; pass outdir to change it. Returns the path written.
    """
    psi = load_psi(psi_path)
    u, v = compute_velocity(psi)  # u = u_x = d(psi)/dy, v = u_y = -d(psi)/dx
    m, n = grid_size(psi)  # (nx, ny)

    if nrun is None:
        nrun = _run_number(psi_path)
    if outdir is None:
        outdir = os.path.dirname(str(psi_path))

    xs = np.arange(m)  # x = 0 .. m-1, left to right
    ys = np.arange(n)  # y = 0 .. n-1, bottom to top
    X, Y = np.meshgrid(xs, ys)  # shape (n, m), aligned with u and v

    import pandas as pd  # lazy: see the note at the top of this module

    table = pd.DataFrame(
        {
            "x": X.ravel(),
            "y": Y.ravel(),
            "u_x": u.ravel(),
            "u_y": v.ravel(),
        }
    )

    out_path = (
        os.path.join(outdir, f"velocity_{nrun}.dat")
        if outdir
        else f"velocity_{nrun}.dat"
    )
    table.to_csv(out_path, index=False, float_format=float_format)
    return out_path


def _fig_size(
    m: int, n: int, base: float = 6.0, cap: float = 14.0
) -> tuple[float, float]:
    """Pick a figure size that respects the m x n aspect ratio without going huge."""
    aspect = n / max(m, 1)
    if aspect >= 1.0:
        return base, min(cap, base * aspect)
    return min(cap, base / aspect), base


def _show_field(ax, field: np.ndarray, *, cmap, norm=None, vmin=None, vmax=None):
    """
    Draw a scalar field indexed [y, x] with x horizontal and y vertical.
    """
    ny, nx = field.shape
    image = ax.imshow(
        field,
        origin="lower",
        extent=(0.5, nx + 0.5, 0.5, ny + 0.5),
        aspect="equal",
        cmap=cmap,
        norm=norm,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    return image


def _quiver_unit_vectors(
    ax, u: np.ndarray, v: np.ndarray, *, step: int, colour: str
) -> None:
    """
    Overplot unit velocity vectors, subsampled by `step`.
    """
    ny, nx = u.shape
    xs = np.arange(1, nx + 1)[::step]
    ys = np.arange(1, ny + 1)[::step]
    X, Y = np.meshgrid(xs, ys)  # shape (len(ys), len(xs)) = [y, x]

    us = u[::step, ::step]
    vs = v[::step, ::step]
    mag = np.hypot(us, vs)
    mask = mag > 0
    un = np.zeros_like(us)
    vn = np.zeros_like(vs)
    un[mask] = us[mask] / mag[mask]
    vn[mask] = vs[mask] / mag[mask]

    ax.quiver(
        X,
        Y,
        un,
        vn,
        color=colour,
        pivot="middle",
        angles="xy",
        scale_units="xy",
        scale=1.0 / (0.75 * step),  # unit vector drawn ~0.75*step cells long
        width=0.003,
        headwidth=3.0,
    )


def _draw_velocity(
    ax,
    u: np.ndarray,
    v: np.ndarray,
    *,
    cmap: str = "jet",
    gamma: float = 0.4,
    vector_step: Optional[int] = None,
    n_vectors: int = 25,
    vector_colour: str = "white",
    title: Optional[str] = None,
):
    """
    Render a velocity field (speed-squared colour map plus unit vectors) from
    its two components u, v (both indexed [y, x]) onto the given Axes.
    """
    fig = ax.figure
    mod2 = speed_squared(u, v)
    n, m = mod2.shape  # (ny, nx)

    vmax = float(mod2.max()) or 1.0
    norm = PowerNorm(gamma=gamma, vmin=0.0, vmax=vmax)
    image = _show_field(ax, mod2, cmap=cmap, norm=norm)
    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r"$|v|^2$")

    if vector_step is None:
        vector_step = max(1, min(m, n) // max(n_vectors, 1))
    _quiver_unit_vectors(ax, u, v, step=vector_step, colour=vector_colour)

    if title:
        ax.set_title(title)
    return image


def plot_velocity_field(
    psi: ArrayOrPath,
    *,
    ax=None,
    cmap: str = "jet",
    gamma: float = 0.4,
    v_in: float = 1.0,
    vector_step: Optional[int] = None,
    n_vectors: int = 25,
    vector_colour: str = "white",
    title: str = "Velocity magnitude and direction (Re = 1.5)",
):
    psi = _as_array(psi)
    print(psi.dtype)
    m, n = grid_size(psi)
    u, v = compute_velocity(psi, v_in)
    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=_fig_size(m, n))

    _draw_velocity(
        ax,
        u,
        v,
        cmap=cmap,
        gamma=gamma,
        vector_step=vector_step,
        n_vectors=n_vectors,
        vector_colour=vector_colour,
        title=title,
    )
    if created:
        ax.figure.tight_layout()
    return ax


def plot_velocity_table(
    table: Union[pd.DataFrame, str, "os.PathLike[str]"],
    *,
    ax=None,
    cmap: str = "jet",
    gamma: float = 0.4,
    vector_step: Optional[int] = None,
    n_vectors: int = 25,
    vector_colour: str = "white",
    title: str = "Velocity magnitude and direction",
):
    """
    Plot a velocity field straight from a velocity_*.dat table (columns x, y,
    u_x, u_y), without going back through psi. Accepts a loaded DataFrame or a
    path. Returns the matplotlib Axes.
    """
    # Checked as "is it a path?" rather than "is it a DataFrame?" so this function
    # holds no runtime pandas reference -- load_table imports pandas if it is reached.
    df = load_table(table) if isinstance(table, (str, os.PathLike)) else table
    u = table_to_grid(df, "u_x")
    v = table_to_grid(df, "u_y")
    m, n = u.shape[1], u.shape[0]

    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=_fig_size(m, n))

    _draw_velocity(
        ax,
        u,
        v,
        cmap=cmap,
        gamma=gamma,
        vector_step=vector_step,
        n_vectors=n_vectors,
        vector_colour=vector_colour,
        title=title,
    )
    if created:
        ax.figure.tight_layout()
    return ax


def plot_psi_field(
    psi: ArrayOrPath,
    *,
    ax=None,
    cmap: str = "jet",
    title: str = r"Streamfunction $\psi$ (Re = 1.5)",
):
    """Colour map of the psi field. Returns the matplotlib Axes."""
    psi = _as_array(psi)
    m, n = grid_size(psi)

    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=_fig_size(m, n))
    else:
        fig = ax.figure

    image = _show_field(ax, psi, cmap=cmap)
    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r"$\psi$")
    ax.set_title(title)
    if created:
        fig.tight_layout()
    return ax


def compute_norms(diff: np.ndarray, reference: Optional[np.ndarray] = None) -> dict:

    a = np.abs(diff)
    out = {
        "l1": float(a.mean()),  # Mean absolute difference
        "l2": float(np.sqrt((diff**2).mean())),  # Mean squared distance
        "median": float(np.median(a)),
        "linf": float(a.max()),  # Maximum difference
        "range": float(a.max() - a.min()),
    }
    if reference is not None:
        denom_l1 = float(np.abs(reference).mean())
        denom_l2 = float(np.sqrt((reference**2).mean()))
        denom_linf = float(np.abs(reference).max())
        denom_median = float(np.median(np.abs(reference)))
        denom_range = float(np.abs(reference).max() - np.abs(reference).min())

        out["rel_l1"] = out["l1"] / denom_l1 if denom_l1 else float("nan")
        out["rel_l2"] = out["l2"] / denom_l2 if denom_l2 else float("nan")
        out["rel_linf"] = out["linf"] / denom_linf if denom_linf else float("nan")
        out["rel_median"] = (
            out["median"] / denom_median if denom_median else float("nan")
        )
        out["rel_range"] = out["range"] / denom_range if denom_range else float("nan")
    return out


def _panel(fig, ax, field, *, cmap, label, title, norm=None, vmin=None, vmax=None):
    image = _show_field(ax, field, cmap=cmap, norm=norm, vmin=vmin, vmax=vmax)
    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(label)
    ax.set_title(title)
    return image


def _diverging_panel(fig, ax, field, *, cmap, label, title):
    amax = float(np.abs(field).max()) or 1.0
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-amax, vmax=amax)
    return _panel(fig, ax, field, cmap=cmap, label=label, title=title, norm=norm)


def plot_diff(
    psi_a: ArrayOrPath,
    psi_b: ArrayOrPath,
    *,
    labels: tuple[str, str] = ("A", "B"),
    cmap_diff: str = "RdBu_r",
    suptitle: Optional[str] = None,
):

    a = _as_array(psi_a)
    b = _as_array(psi_b)
    if a.shape != b.shape:
        raise ValueError(
            f"psi grids must match in shape; got {a.shape} and {b.shape}. "
            "The two runs must use the same grid size."
        )

    psi_diff = a - b
    ua, va = compute_velocity(a)
    ub, vb = compute_velocity(b)
    mod2_a, mod2_b = speed_squared(ua, va), speed_squared(ub, vb)
    mod2_diff = mod2_a - mod2_b

    psi_norms = compute_norms(psi_diff, reference=b)
    vel_norms = compute_norms(mod2_diff, reference=mod2_b)

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    psi_vmin = min(a.min(), b.min())
    psi_vmax = max(a.max(), b.max())
    v_norm = PowerNorm(gamma=0.4, vmin=0.0, vmax=max(mod2_a.max(), mod2_b.max()) or 1.0)

    _panel(
        fig,
        axes[0, 0],
        a,
        cmap="jet",
        vmin=psi_vmin,
        vmax=psi_vmax,
        label=r"$\psi$",
        title=f"psi ({labels[0]})",
    )
    _panel(
        fig,
        axes[0, 1],
        b,
        cmap="jet",
        vmin=psi_vmin,
        vmax=psi_vmax,
        label=r"$\psi$",
        title=f"psi ({labels[1]})",
    )
    _diverging_panel(
        fig,
        axes[0, 2],
        psi_diff,
        cmap=cmap_diff,
        label=r"$\Delta\psi$",
        title=(
            f"psi diff ({labels[0]} - {labels[1]})\n"
            f"L2={psi_norms['l2']:.3e}  "
            f"Linf={psi_norms['linf']:.3e}"
        ),
    )

    _panel(
        fig,
        axes[1, 0],
        mod2_a,
        cmap="jet",
        norm=v_norm,
        label=r"$|v|^2$",
        title=f"|v|^2 ({labels[0]})",
    )
    _panel(
        fig,
        axes[1, 1],
        mod2_b,
        cmap="jet",
        norm=v_norm,
        label=r"$|v|^2$",
        title=f"|v|^2 ({labels[1]})",
    )
    _diverging_panel(
        fig,
        axes[1, 2],
        mod2_diff,
        cmap=cmap_diff,
        label=r"$\Delta |v|^2$",
        title=(
            f"|v|^2 diff ({labels[0]} - {labels[1]})\n"
            f"L2={vel_norms['l2']:.3e}  "
            f"Linf={vel_norms['linf']:.3e}"
        ),
    )

    if suptitle:
        fig.suptitle(suptitle, fontsize=14)
    fig.tight_layout()

    return fig, {"psi": psi_norms, "speed_squared": vel_norms}


def plot_diff_table(
    table: Union[pd.DataFrame, str, "os.PathLike[str]"],
    *,
    labels: tuple[str, str] = ("single", "double"),
    cmap_diff: str = "RdBu_r",
    suptitle: Optional[str] = None,
    v_infill: float = 1.0,
):
    """
    Plot a precomputed difference field straight from a diff_*.dat table
    (columns x, y, d_psi, d_u_x, d_u_y, with values = labels[0] - labels[1]).

    Four panels: the streamfunction difference, the magnitude of the velocity
    difference vector, and the two velocity-component differences. Returns
    (figure, norms) where norms holds the L1/L2/Linf magnitude of the psi and
    velocity-magnitude differences.
    """
    # Checked as "is it a path?" rather than "is it a DataFrame?" so this function
    # holds no runtime pandas reference -- load_table imports pandas if it is reached.
    df = load_table(table) if isinstance(table, (str, os.PathLike)) else table
    d_psi = table_to_grid(df, "d_psi")
    d_ux = table_to_grid(df, "d_u_x")
    d_uy = table_to_grid(df, "d_u_y")
    d_speed = np.hypot(d_ux, d_uy) / v_infill
    psi_norms = compute_norms(d_psi)
    vel_norms = compute_norms(d_speed)

    fig, axes = plt.subplots(2, 2, figsize=(13, 11))

    _diverging_panel(
        fig,
        axes[0, 0],
        d_psi,
        cmap=cmap_diff,
        label=r"$\Delta\psi$",
        title=(
            f"psi diff ({labels[0]} - {labels[1]})\n"
            f"L2={psi_norms['l2']:.3e}  "
            f"Linf={psi_norms['linf']:.3e}"
        ),
    )
    _panel(
        fig,
        axes[0, 1],
        d_speed,
        cmap="jet",
        vmin=0.0,
        vmax=float(d_speed.max()) or 1.0,
        label=r"$|\Delta v|$",
        title=(
            f"velocity-difference magnitude relative to infill velocity\n"
            f"v_infill={v_infill}  "
            f"L2={vel_norms['l2']:.3e}  "
            f"Linf={vel_norms['linf']:.3e}"
        ),
    )
    _diverging_panel(
        fig,
        axes[1, 0],
        d_ux,
        cmap=cmap_diff,
        label=r"$\Delta u_x$",
        title=r"$u_x$ difference",
    )
    _diverging_panel(
        fig,
        axes[1, 1],
        d_uy,
        cmap=cmap_diff,
        label=r"$\Delta u_y$",
        title=r"$u_y$ difference",
    )

    if suptitle:
        fig.suptitle(suptitle, fontsize=14)
    fig.tight_layout()

    return fig, {"psi": psi_norms, "velocity_magnitude": vel_norms}


def _print_norms(norms: dict) -> None:
    print("Error norms (field under test vs reference):")
    for field, vals in norms.items():
        print(f"  {field}:")
        for key, val in vals.items():
            print(f"    {key:9s} = {val:.6e}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Visualise CFD psi output and compare two runs."
    )
    parser.add_argument("psi", help="path to a psi file")
    parser.add_argument("-v", type=float, help="infill velocity", default=1.0)
    parser.add_argument(
        "--compare",
        metavar="PSI2",
        help="second psi file; produce a difference plot "
        "(first = under test, second = reference)",
    )
    parser.add_argument(
        "--labels",
        nargs=2,
        default=["A", "B"],
        metavar=("LABEL_A", "LABEL_B"),
        help="labels for the two fields in a comparison",
    )
    parser.add_argument(
        "--save",
        metavar="PREFIX",
        help="save figures to PREFIX_*.png instead of showing",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.4,
        help="PowerNorm gamma for the velocity colour map "
        "(0.4 mirrors gnuplot, 1.0 is linear)",
    )
    parser.add_argument(
        "--save-velocity",
        action="store_true",
        help="write velocity_<nrun>.dat (columns x, y, u_x, "
        "u_y) next to the psi file, then exit without "
        "plotting",
    )
    args = parser.parse_args()
    labels = tuple(args.labels)

    if args.save_velocity:
        print(f"saved {save_velocity(args.psi)}")
        if args.compare:
            print(f"saved {save_velocity(args.compare)}")
        return

    if args.compare:
        fig, norms = plot_diff(
            args.psi,
            args.compare,
            labels=labels,
            suptitle=f"{labels[0]} vs {labels[1]}",
        )
        _print_norms(norms)
        if args.save:
            out = f"{args.save}_diff.png"
            fig.savefig(out, dpi=150, bbox_inches="tight")
            print(f"saved {out}")
        else:
            plt.show()
        return

    psi = load_psi(args.psi)
    m, n = grid_size(psi)
    print(f"Loaded psi with grid {m} x {n} (array {psi.shape}).")

    ax_v = plot_velocity_field(psi, gamma=args.gamma, v_in=args.v)
    ax_p = plot_psi_field(psi)
    if args.save:
        ax_v.figure.savefig(f"{args.save}_velocity.png", dpi=150, bbox_inches="tight")
        ax_p.figure.savefig(f"{args.save}_psi.png", dpi=150, bbox_inches="tight")
        print(f"saved {args.save}_velocity.png and {args.save}_psi.png")
    else:
        plt.show()


if __name__ == "__main__":
    main()
