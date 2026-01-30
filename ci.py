import jax, jax.numpy as jnp, jaxopt; jax.config.update('jax_enable_x64', True)
from jax.scipy.special import betainc

def fdtr(dfn, dfd, x):
    return betainc(dfn/2, dfd/2, x*dfn/(x*dfn+dfd))
def f_compare(best_fit_chisqr, new_fit_chisqr):
    nfree = 1043
    nfix = 1
    dchi = new_fit_chisqr / best_fit_chisqr - 1
    return fdtr(nfix, nfree, dchi*nfree)

pixel_values = 
R_abk = 
synth_rho = 
synth_sig = 
N_inv = jnp.diag(1/synth_sig**2)
Lt = jnp.diag(1/synth_sig)
r = synth_rho - R_abk @ 10**pixel_values
best_fit_chisqr = r.T @ N_inv @ r
def jaxopt_fit(pixel_idx, pixel_value, pixel_values):
    def residuals(params):
        P = params.at[pixel_idx].set(pixel_value)
        r = synth_rho - R_abk @ 10**P
        return Lt @ r
    opt_params, state = jaxopt.LevenbergMarquardt(residuals, jit=True).run(pixel_values)
    P = opt_params.at[pixel_idx].set(pixel_value)
    r = synth_rho - R_abk @ 10**P
    return r.T @ N_inv @ r

@jax.jit
def calculate_ci(pixel_idx, pixel_values):
    pixel_value = pixel_values[pixel_idx]
    def calc_prob(val):
        new_fit_chisqr = jaxopt_fit(pixel_idx, val, pixel_values)
        prob = f_compare(best_fit_chisqr, new_fit_chisqr)
        return prob - 0.6826894921370859
    root = jaxopt.Bisection(calc_prob, pixel_value, 3, jit=True, check_bracket=False).run(pixel_value).params
    return root
calculate_cis = jax.vmap(calculate_ci,(0,None))
cis = calculate_cis(jnp.arange(1044), pixel_values)
