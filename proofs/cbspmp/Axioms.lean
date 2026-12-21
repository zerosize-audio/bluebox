import CbSpmpProofs

/-! Axiom audit: every theorem may depend only on `propext`, `Classical.choice` and
`Quot.sound`. `check.sh` checks this output. -/

#print axioms CbSpmp.phi_mid_exact
#print axioms CbSpmp.phi_mid_handover_wrong
#print axioms CbSpmp.q_interpolates
#print axioms CbSpmp.q_handover_wrong
#print axioms CbSpmp.stencil_taylor_shift
#print axioms CbSpmp.hermite_interpolates
#print axioms CbSpmp.ev1_is_deriv
#print axioms CbSpmp.event_split
#print axioms CbSpmp.ring_reversed_is_convolution
#print axioms CbSpmp.integral_shift
#print axioms CbSpmp.monomial_integral_symm
#print axioms CbSpmp.poly_integral_symm
#print axioms CbSpmp.taylor_shift
#print axioms CbSpmp.domain_scale
#print axioms CbSpmp.legendre_lift
#print axioms CbSpmp.mean_removal
#print axioms CbSpmp.bernstein_positive
#print axioms CbSpmp.sin_cycles_reduce
#print axioms CbSpmp.sin_cycles_reflect_pos
#print axioms CbSpmp.sin_cycles_reflect_neg
#print axioms CbSpmp.ring_projection_exact
