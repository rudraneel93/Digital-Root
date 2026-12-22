# Checks made in response to the ScienceOpen review (Danilov, 2026)

These scripts share no code with the rest of `digitdyn`. They were used to verify
every numerical claim of the review and the corrected statements in the revised
manuscript. Run them from this directory.

| file | checks | output |
|---|---|---|
| `quick_checks.py` | items 1, 5, 8, 9, 15: the orbits 1→…→26 (base 10, σ=1) and 1→…→2b−1 (b=2^m), the σ=69 orbit leaving 10^3, f(279), the need for 9∣a in Thm 6.2, the base-2 orbit reaching 144 | stdout |
| `cycle_counts.py` | item 3: full counts Z(5)=2036, Z(6)=21662 vs prefix sums 2026, 21566 (L=3) | stdout |
| `resonance_scan.py 12 200` | item 4: exact T(D)/10^D and the resonance approximation for every 12 ≤ D ≤ 200 | `resonance_12_200.txt` (D, exact, resonance, abs. error) |
| `extrema.py` | item 6: all local extrema of √(log10 D)·R(D), 100 ≤ D ≤ 2500 (e.g. 884/996: 1.20185) | stdout |
| `climb.c` | items 5, 7, 15: independent C climb checker (Brent cycle detection, no memoisation). `./climb 10 range 0 19953 0 20026` reproduces the certificate for 10^2225; `theta` and `ratio` modes give θ_L and the 1.191 / 1.71 coefficients | `cert_b10_S19953.txt`, `cert_original_domain.txt`, `cert_b2.txt`, `ratio_b*.txt` |
| `cb.c` | item 1: sup of orbit max/(σ+x0+1)^2 over σ, x0 ≤ 2000 for b = 2,4,6,8,10,16 (26/9 in base 10) | stdout |
| `b2_ext*.txt` | not in the paper: with L = 24 every σ ≤ 8170 passes (σ = 8171 fails), so the base-2 certificate extends to all n < 2^8194 | |

Build: `clang -O3 -o climb climb.c` (same for `cb.c`).
