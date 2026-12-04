"""Check the fixed nonlinear station response after two unsampled calendar days."""
from station_hinge import run


if __name__ == "__main__":
    run(gap_days=2)
