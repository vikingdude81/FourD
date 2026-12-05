# Degeneracy lemma (notes toward a proof) — why single deletions are equivalent

## Empirical base
- §5.22 (E8): for the 600-cell, deleting any single vertex yields
  rotationally equivalent substrates — verified computationally for all
  120 deletions; invariant order parameters identical.
- §5.23: the same equivalence fails for 2-deletion families (orbit
  splits by chord distance).
- Adjacent program: weight relative-distortion uniform ~5.8% across all
  24 layers while functional relative-distortion varies 0.27-0.86 —
  symmetric micro-structure, asymmetric function (consistent theme:
  degeneracy lives in the carrier, not the function).

## Conjectured lemma (informal)
Let G be a distance-transitive (or vertex/edge-antipodal transitive)
graph Gamma embedded in S^3 with automorphism group acting transitively
on V, and let M(G \ {v}) be any rotation-invariant observable of the
induced competitive-selection steady state. Then M(G \ {v}) is
independent of v.

## Proof sketch
1. Distance-transitivity of the 600-cell graph gives Aut(Gamma) = Weyl
   group F4 (order 1200, binary extension 2F4) acting transitively on V.
2. For v, w in V there is g in Aut(Gamma) with g(v) = w; g extends to an
   orthogonal transformation of R^4 (the canonical embedding), so
   g(G \ {v}) = G \ {w} isometry.
3. The engine functional Phi(substrate) -> steady-state statistics is
   constructed only from inner products (pulls, distances to preference
   vertices) and rotation-invariant noise; hence Phi is Aut-equivariant:
   Phi(g.S) = g.Phi(S), and any rotation-invariant observable M obeys
   M(Phi(g.S)) = M(Phi(S)).
4. Therefore M(G \ {v}) = M(G \ {w}) for all v, w. QED modulo step 3
   formalization of "noise is rotation-invariant" (tangent-isotropic
   Gaussian — true for our tangent_noise) and "embedding is canonical".

## What the lemma does NOT say
- It does not say deletion vs non-deletion are equivalent (E7: they are
  not: M(full)=0.083 vs M(del1)=0.936).
- It does not extend to multi-deletion orbits: two deletions split into
  classes by pairwise chord (edge, pentagon-diagonal, antipodal, ...),
  matching §5.23's orbit structure.
- It is a statement about the SUBSTRATE's automorphism group, not about
  the dynamics: dynamics only need equivariance. Alignment engines
  satisfy equivariance too, which is why §5.31's equality
  M(full)=M(del1) at every K is ALSO consistent with pure equivariance —
  degeneracy + gap-blindness are independent failures; the Law needs a
  symmetry-BREAKING mechanism (rival removal), not just an asymmetric
  substrate.

## To do
- [ ] Make step 3 precise: define the engine as a map on isometry
      classes; prove equivariance for our exact update rule.
- [ ] Compute the general orbit-counting formula for k-deletions of
      distance-transitive polytopes (Burnside over Aut(G) on k-subsets)
      and check against §5.23's observed 2-deletion classes.
- [ ] Check whether E8's seed-103 indexing covered all 120 or a sample;
      if sample, extend to full 120 (cheap: 120 short runs).
