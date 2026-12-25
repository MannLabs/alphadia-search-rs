# Problem

In data-independent acquisition, the instrument fragments all precursors in an isolation
window together. Two peptides that elute at the same time in the same window therefore give
one mixed MS2 spectrum. The search can report both peptides, and each one claims the same
fragment peaks. Only one of them can own that signal.

Fragment competition makes this assignment exclusive. Two candidates compete if one isolation
window holds both, if their retention times are closer than the RT tolerance, and if they
share three fragment ions or more within `mass_tol_ppm`. The candidate with the better score
keeps the signal:

```text
one isolation window, candidates sorted by proba (best first)

               rt →   10.0 s    10.5 s    20.0 s
  A  proba 0.01         ●                            ions { a b c d e }
  B  proba 0.20                   ●                  ions { a b c f g }
  C  proba 0.40                              ●       ions { a b c f g }

  A ↔ B   0.5 s apart, 3 shared ions (a, b, c)   →  B loses its fragments
  B ↔ C   B already lost, so it invalidates nothing
  A ↔ C   10 s apart, so they never compete

  result   A ✓   B ✗   C ✓
```

The second comparison shows a rule that is not obvious. A candidate that loses does not
compete again. It cannot invalidate another candidate, and no other candidate can invalidate
it. The order of the comparisons therefore decides which candidates survive. For this reason,
this module sorts the candidates itself. It does not use the row order of the
caller.

# Input

These arrays give one value per candidate. They all have the length `n_candidates`:

| array | dtype | meaning |
|---|---|---|
| `precursor_mz` | f32 | observed precursor m/z. It selects the isolation windows |
| `precursor_charge` | u8 | precursor charge. It places the isotopes in the isolation windows |
| `precursor_idx` | i64 | candidate identifier. It breaks a `proba` tie |
| `proba` | f64 | candidate score. A **lower** value is better |
| `rt_observed` | f32 | observed retention time in seconds |
| `frag_start_idx` | i64 | first ion of this candidate in `fragment_mz` |
| `frag_stop_idx` | i64 | last ion of this candidate in `fragment_mz`, exclusive |

Two more inputs are common to all candidates:

| array | dtype | meaning |
|---|---|---|
| `fragment_mz` | f32 | the fragment m/z of all candidates, in one flat array |
| `dia_data` | `DIAData` | the run; it gives the isolation windows and the cycle time |

# Output

A `bool` mask with the length `n_candidates`, in the candidate order of the caller. A `true`
value shows that the candidate keeps its fragments. The candidate order has no effect on the
result. If you give the same candidates in a different order, the same candidates survive.

# Algorithm

**1. Find the windows of each candidate.** `dia_data` gives the m/z range of each window. A
candidate is in each window that holds any m/z from its monoisotopic peak to its second
isotope, `precursor_mz + 2 × 1.003355 / precursor_charge` (`crate::window_groups`). The
quadrupole isolates the isotopes too, so their fragments are in the MS2 spectra of those
windows. A candidate in the overlap of two windows, or with isotopes in the next window, is
therefore in both windows:

```text
  m/z →   [400, 425)          [424, 450)
           window 0            window 1

           A  412.3, z 2   →  window 0
           B  424.5, z 2   →  windows 0 and 1 (overlap)
           C  423.5, z 2   →  windows 0 and 1 (isotopes at 424.0 and 424.5)
           D  431.0, z 2   →  window 1
```

Two candidates compete if they share one window. Here A, B and C compete with each other, and
B, C and D compete with each other, but A and D never compete.

**2. Set the RT tolerance.** It is `rt_tol_seconds`, or `rt_tol_cycles` times the mean cycle
time of `dia_data` if that is longer. One elution peak spans a few cycles, so with a slow
cycle a fixed number of seconds can be less than one cycle. Two candidates one cycle apart
then never compete, although they can share the same signal.

**3. Sort all candidates** by `proba` in increasing order. `precursor_idx` in increasing
order breaks a tie.

**4. Compare the candidates** in this order. Each valid candidate competes against all valid
candidates that are later in the order and share one of its windows. If the two retention
times are closer than the RT tolerance, and if the two candidates share three ions or more,
the later candidate loses its fragments.

To count the shared ions, the competition compares each pair of m/z values against
`mass_tol_ppm`. The ppm value is relative to the ions of the candidate that claims the
signal:

```text
mass_tol_ppm = 15

  A ions   500.100   612.250   730.400   845.550
  B ions   500.103   612.256   730.900
             6 ppm     10 ppm    684 ppm

  ions within the tolerance: 2  <  3  →  the overlap is a coincidence
```

A candidate can be in more than one window, so the windows are not independent. The
comparisons are therefore sequential, in the order of step 3. The candidates of each window
are sorted by retention time, so each comparison looks only at the candidates within the RT
tolerance.

# Contract

- `precursor_idx` breaks a `proba` tie. The input values therefore give the result, and the
  row order has no effect.
- A float input that contains NaN is an error. A NaN loses each comparison. It can therefore
  change which candidates survive.
- The retention time tolerance and the ppm tolerance are exclusive (`<`). The threshold for
  shared ions is inclusive (`>= 3`).
- Window limits are half-open, `[lower, upper)`.
- If no window holds a candidate, the candidate competes only with the other candidates
  outside all windows. This occurs only if the m/z is outside the acquisition range.
- A charge of 0 is an error.
- Each fragment range must be inside `fragment_mz`. A range outside `fragment_mz` is an
  error.
