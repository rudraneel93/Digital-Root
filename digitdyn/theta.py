"""Thresholds theta_L of the table after Lemma scale (Section Convergence).

L_min(sigma) is the least L such that no entry x < sigma + (b-1)L + 1 of the
half-line map g_sigma climbs to b^L or above. theta_L is the least sigma with
L_min(sigma) > L, so every sigma < theta_L satisfies L_min(sigma) <= L.

python3 -m digitdyn.theta     # prints the table and writes data/theta_table.txt
"""
from .climbcert import max_height

COLUMNS = [(10, 3), (10, 4), (10, 5), (10, 6), (2, 10), (2, 12), (2, 14), (2, 16), (2, 18)]


def theta(b, L):
    M = b ** L
    sigma = 0
    while max_height(b, sigma, sigma + (b - 1) * L + 1) < M:
        sigma += 1
    return sigma


def main():
    lines = ["b   L   theta_L   b^L/theta_L^2"]
    for b, L in COLUMNS:
        t = theta(b, L)
        lines.append(f"{b:<3} {L:<3} {t:<9} {b ** L / t ** 2:.2f}")
    text = "\n".join(lines)
    print(text)
    open("digitdyn/data/theta_table.txt", "w").write(text + "\n")


if __name__ == "__main__":
    main()
