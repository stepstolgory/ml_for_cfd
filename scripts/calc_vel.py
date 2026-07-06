from plotter import save_velocity
import argparse
import glob
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("psi_folder")
    args = parser.parse_args()

    pattern = os.path.join(args.psi_folder, "psi*.dat")
    for file in sorted(glob.glob(pattern)):
        try:
            out = save_velocity(file)
            print(f"saved {out}")
        except ValueError as e:
            print(f"skipped {file}: {e}")


if __name__ == "__main__":
    main()
