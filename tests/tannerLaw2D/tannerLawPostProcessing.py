import numpy as np
import matplotlib.pyplot as plt 

plt.close('all')

def fit_tanners_law(t, R, t_min=None, t_max=None):
    """
    Fit R(t) = K * t^(1/7) using linear least squares.

    Parameters
    ----------
    t : array
        Simulation times.
    R : array
        Contact-line radii.
    t_min, t_max : float
        Optional fitting interval.

    Returns
    -------
    K : float
        Best-fit prefactor.
    R_fit : array
        Fitted contact-line radii.
    """

    t = np.asarray(t, dtype=float)
    R = np.asarray(R, dtype=float)

    mask = (t > 0) & np.isfinite(t) & np.isfinite(R)

    if t_min is not None:
        mask &= t >= t_min

    if t_max is not None:
        mask &= t <= t_max

    t_fit = t[mask]
    R_data = R[mask]

    x = t_fit**(1/7)

    # Linear least-squares fit through the origin
    K = np.sum(x * R_data) / np.sum(x**2)

    R_fit = K * t**(1/7)

    return K, R_fit

A_vals = 0.1
kappa = 0.02
sigma = np.sqrt(8*A_vals/9)
plt.figure(figsize=(8, 5))

# fileName = "/home/zcandels/tannersLaw/tests/tannerLaw2D/M1_A1_tauL0.1_viscRatio50/simulation_log.txt"
# dataArr = np.loadtxt(fileName, skiprows = 1, usecols=(0, 1, 2, 3))

# fileName = "/home/zcandels/tannersLaw/tests/tannerLaw2D/M10_A2_tauL1_viscRatio50/simulation_log.txt"
# dataArr = np.loadtxt(fileName, skiprows = 1, usecols=(0, 1, 2, 3))

fileName = "/home/zcandels/tannersLaw/tests/tannerLaw2D/M1_A2_tauL0.1_viscRatio50/simulation_log.txt"
dataArr = np.loadtxt(fileName, skiprows = 1, usecols=(0, 1, 2, 3))


Tstart = 100
Tend = 250

times = dataArr[:, 0]
clPos = dataArr[:, 1]
times = times[:] - times[0]
clPos = clPos[:] - clPos[0]
diff = max(times[Tstart:Tend]**(1/7) - (clPos[Tstart:Tend]) )
clPos = clPos + diff - 0.05
clPos = clPos/2

label = rf"$\sigma$ = {sigma:.2g}"


plt.loglog(times[Tstart:Tend], clPos[Tstart:Tend], 'o',
     markersize=3,
     label="Simulation")
plt.loglog(times[Tstart:Tend], times[Tstart:Tend]**(1/7)/2, label="Theory")

plt.rcParams['text.usetex'] = True
plt.xlabel(r'$t^*$', size=22)
plt.ylabel(r'$r_{cl}^*/R_0$', size=22)
plt.legend()
plt.grid()
plt.show()