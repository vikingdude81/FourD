# E12b PRE-REG: noise-type × fatigue-steering in Vicsek emergence (2026-12-07)

Inspiration: arXiv 2611.33988 (Cai et al.) — density-induced emergence is
continuous-like under intrinsic (angular) noise but ABRUPT under extrinsic
(vectorial) noise. FourD §5.31 already uses gap-blind Vicsek as a
Law-of-Absence engine. This experiment asks whether the transition-TYPE
itself is carried by a steering channel that can be absent.

## Engine (faithful to paper Eqs 1–3)
- r_i(t+dt) = r_i + v_i dt, PBC L×L, R=1, dt=1, v0=0.5.
- INTRINSIC: theta = Arg[sum_j v_j] + eta_in * xi, xi ~ U[-pi,pi], eta_in=0.4.
- EXTRINSIC: theta = Arg[sum_j (v_j + eta_ex * u_i)], u_i random unit vector,
  eta_ex=0.6.
- Observable: global order phi0 = |sum v_i| / sum |v_i|, steady mean over
  final 4e4 steps after burn-in, averaged over seeds.

## Twist (the FourD arm)
Per-particle alignment gain lam_i in [0,1] multiplies the alignment signal
before Arg. Depletion coupling (fatigue):
  lam_i <- clip(lam_i - c*|dtheta_align| + g*(1-lam_i), 0, 1),  c=3e-4, g=3e-4.
CALIBRATION AMEND (pre-run, smoke seed 9201 only): original c=2e-3/g=2e-4
saturated lam_ss~0.09, turning the arm into a noise GATE (phi_ex rose to
0.98 — extrinsic noise rides the alignment signal, so channel-absence
blocks the noise itself). Weakened to c=g=3e-4 (lam_ss ~ 0.5-0.7 at
typical usage) so the arm perturbs transition type without gating noise.
State-matched NULL control (standing requirement): lam_i frozen at the same
time-averaged value per particle, coupling removed.

## Pre-registered hypotheses (measure on phi0(rho0) curves, rho0 in
{0.5,1.0,1.5,2.0,2.5,3.5,5.0}, L=40, N=rho0*L^2, 2e4 burn-in + 4e4 sample)
- H1 (replication): extrinsic-noise phi0(rho0) rises more abruptly
  (larger max slope, wider low-phi plateau below threshold) than intrinsic,
  at lam=1 (no fatigue). Positive iff max|dphi0/drho0| ratio extr/intr >= 1.5.
- H2 (absence changes type): under EXTRINSIC noise with fatigue coupling ON,
  the abrupt jump softens: max slope drops by >= 30% vs lam=1 arm, at
  matched mean-lam. Collapse = no drop.
- H3 (specificity): the state-matched null must NOT reproduce the H2
  softening (null max slope within 10% of lam=1 arm). If it does, H2 is void.
- H4 (intrinsic immunity): under INTRINSIC noise, fatigue coupling changes
  max slope by < 15% (continuity already absent; channel can't be absent
  twice).

## Seeds / fan-out
Seeds 9201+9205 (5), both noise types × 3 arms = 6 configs × 7 densities.
Split: X99 seeds 9201-9203, 4070Ti seeds 9204-9205 (1-thread rule).
One-shot ssh jobs only; no islands collide (X99 idle, family box one-shot).

Decision rule: report all 6 phi0(rho0) curves + slope table. Events are
two-sided: a clean H1 replication with H2 collapse is a NULL (transition
type is noise-geometry, not channel-carried) and gets logged as such.
