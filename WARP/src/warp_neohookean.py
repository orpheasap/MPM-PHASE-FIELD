# Compressible neo-Hookean elasticity for the Warp backbone, plane strain with F33 = 1.
#
# Bonet & Wood / Simo form, computed with the full 3x3 F (F33 = 1):
#     sigma = (mu / J) (b - I) + (lam ln J / J) I,                b = F F^T, J = det F
#     psi   = mu/2 (tr b - 3) - mu ln J + lam/2 (ln J)^2         (per unit reference volume)
# lam and mu are the Lame constants of src.warp_hencky.ElasticMaterial. For small strains both
# reduce to linear elasticity, like the Hencky model. float32 throughout (docs/parallel.md).
import warp as wp


@wp.func
def neohookean_cauchy_stress(F: wp.mat33, lam: wp.float32, mu: wp.float32):
    """Cauchy stress sigma = (mu/J)(b - I) + (lam ln J / J) I."""
    b = F * wp.transpose(F)
    J = wp.determinant(F)
    I = wp.identity(n=3, dtype=wp.float32)
    return (mu / J) * (b - I) + (lam * wp.log(J) / J) * I


@wp.func
def neohookean_energy_density(F: wp.mat33, lam: wp.float32, mu: wp.float32):
    """Elastic energy per unit reference volume: mu/2 (tr b - 3) - mu ln J + lam/2 (ln J)^2."""
    b = F * wp.transpose(F)
    lnJ = wp.log(wp.determinant(F))
    return 0.5 * mu * (wp.trace(b) - 3.0) - mu * lnJ + 0.5 * lam * lnJ * lnJ


@wp.kernel
def stress_update_neohookean(F: wp.array(dtype=wp.mat33),
                             lam: wp.float32,
                             mu: wp.float32,
                             sigma: wp.array(dtype=wp.mat33),
                             J: wp.array(dtype=wp.float32),
                             psi: wp.array(dtype=wp.float32)):
    """One thread per particle: neo-Hookean Cauchy stress, J = det F and the energy density.

    Same signature as warp_usl.stress_update, so it is a drop-in for the Hencky update.
    """
    p = wp.tid()
    Fp = F[p]
    sigma[p] = neohookean_cauchy_stress(Fp, lam, mu)
    J[p] = wp.determinant(Fp)
    psi[p] = neohookean_energy_density(Fp, lam, mu)
