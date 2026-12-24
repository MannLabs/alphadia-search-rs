# Splitting shared signal

In a DIA spectrum, one fragment peak can come from several co-eluting peptides. The split divides such a peak between
the peptides that can explain it. The input is the best candidate of each
precursor with a first decoy probability. The output is a set of classifier features on the part of each peptide.

# Model

A peptide `c` has ions `i` with a library intensity `l(c, i)`, the M0 peaks and the M+1 peaks that cannot overlap
another ion of the peptide or of its decoy pair. The library intensity includes the share of the isotope that the
quadrupole window lets through. The observed intensity `y(c, i)` is the sum over the cycles of the peak, weighted by a
Gaussian at the apex of `c`.

**1. Find the claims.** A competitor `q` claims an ion of `c` if

- `q` is plausible (the caller decides this by its first score),
- its precursor is in the window that `c` is read from, and the peak windows of both overlap in time,
- an ion of `q` is within the mass tolerance.

Its expected share of an ion in the window of `c` follows the elution overlap `o(c, q)`: the Gaussian of `q` in the
window of `c`, relative to that in its own window.

**2. Fit the abundances.** The abundance `a(c)` comes from the non-negative least squares fit of `DOCS.md`: all ions of `c`
together with those of the competitors that claim one of them.

**3. Divide the claimed ions** in proportion to the expected intensities:

```text
other(c, i) = y(c, i) · Σ_q a(q) l(q, i) o(c, q) / (a(c) l(c, i) + Σ_q a(q) l(q, i) o(c, q))
```

# Features

The first score, and for the part that stays with the peptide: the abundance, the cosine with the library, the change of
the cosine, the improvement of the fit, the remaining misfit, and the number of ions that others explain by less than
20 %.

The number of claimed ions and the similarity to a competitor are not features. They describe how crowded the library is
around a peptide, which differs between targets and decoys.

# Contract

- Targets and decoys are treated the same; the method does not know which is which.
- The result does not depend on the order of the PSMs.
