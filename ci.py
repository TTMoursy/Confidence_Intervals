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
        P = jnp.concatenate((pixel_values[:pixel_idx], jnp.array([pixel_value]), pixel_values[pixel_idx+1:]))
        r = synth_rho - R_abk @ 10**P
        return Lt @ r
    opt_params, state = jaxopt.LevenbergMarquardt(residuals, jit=True).run(pixel_values)
    P = jnp.concatenate((opt_params[:pixel_idx], jnp.array([pixel_value]), opt_params[pixel_idx+1:]))
    r = synth_rho - R_abk @ 10**P
    return r.T @ N_inv @ r

calculate_cis = jax.vmap(calculate_ci)
cis = calculate_cis(jnp.arange(1044), params)
@jax.jit
def calc_ci(pixel_idx, pixel_values):
    pixel_value = pixel_values[pixel_idx]
    def calc_prob(val):
        new_fit_chisqr = jaxopt_fit(pixel_idx, val, pixel_values)
        prob = f_compare(best_fit_chisqr, new_fit_chisqr)
        return prob - 0.6826894921370859
    root, state = jaxopt.Bisection(calc_prob, pixel_value, 3, jit=True, check_bracket=False)
    return root
