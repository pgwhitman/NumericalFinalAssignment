#Function to examine the order of error as the spatial and temporal resolution changes

import numpy as np
import matplotlib.pyplot as plt
import os
from matplotlib.ticker import LogLocator, LogFormatterMathtext

from schemes import semi_implicit, colocate, stagger
from helpers import l2error, cos_bell, sinwave, exp_sin, analytic_solution


def resolutionErrors(init, schemes, outFile, nx, H, g,
                     endTime=None, xLim=(0, 1),
                     courant=0.5, alpha=0.5,
                     yLim=(None, None)):
    '''
    Plots the relative L2 error in height against spatial resolution
    for different linear shallow-water schemes.

    The Courant number is held constant provided input parameters allow
    (which they do in the usage case in the report) while
    resolution is varied. The timestep is adjusted accordingly, and
    the numerical solution is compared with the analytical solution
    at the final simulation time.

    The convergence rate for each scheme is estimated using a linear
    fit to the logarithm of the error against the logarithm of the
    spatial grid spacing.

    Parameters
    ----------
    init : callable
        Initial condition function, taking (x, L) and returning (h, u).
    schemes : list of callable
        Numerical schemes to compare.
    outFile : str
        Output filename for the plot.
    nx : array-like
        Spatial resolutions (number of grid points) to test.
    H : float
        Mean fluid height.
    g : float
        Gravitational acceleration.
    endTime : float or None
        Final simulation time. If None, defaults to one wave
        propagation time across the domain, L/sqrt(g*H).
    xLim : tuple
        Spatial domain limits. Defaults to (0, 1).
    courant : float
        Target Courant number. Defaults to 0.5.
    alpha : float
        Implicit weighting parameter. Defaults to 0.5.
    yLim : tuple
        Limits for the y-axis. Defaults to (None, None).

    Returns
    -------
    None
    '''

    # Numerical parameters
    L = xLim[1] - xLim[0]
    wave_speed = np.sqrt(g * H)

    if endTime is None:
        endTime = L / wave_speed


    # Colours
    cols = ['blue', 'orange', 'green', 'cyan', 'magenta',
            'brown', 'purple', 'pink', 'red', 'gray']

    # Initialise arrays
    delta_x = np.zeros(len(nx))
    l2errors_h = np.zeros((len(nx), len(schemes)))
    
    # Loop over resolutions
    for n in range(len(nx)):

        #Derive parameters
        dx = L / nx[n]
        dt = courant * dx / wave_speed

        #nt should be an integer due to the design of the input parameters - this flags
        # if this has been done incorrectly
        nt = endTime / dt
        if not np.isclose(nt, round(nt)):
            raise ValueError(f"nt must be an integer, but calculated nt = {nt}")

        nt = int(round(nt))
        dt = endTime / nt

        delta_x[n] = dx

        #Initialise x array
        x = np.linspace(xLim[0], xLim[1], nx[n], endpoint=False)

        C = wave_speed * dt / dx
        print(f"nx = {nx[n]}, Courant number = {C:.4f}")

        # Initial conditions
        h0, u0 = init(x, L)

        # Analytic solution at endtime
        h_an, u_an = analytic_solution(x, endTime, L, g, H, init)

        # Loop over schemes
        for i, scheme in enumerate(schemes):

            h = h0.copy()
            u = u0.copy()

            #Propagate in time
            for t in range(nt):
                scheme(h, u, H, g, dx, dt, alpha)

            #Calculate and store errors
            l2errors_h[n, i] = l2error(h, h_an)

    # Plot errors
    plt.figure()

    for i, scheme in enumerate(schemes):

        #Find 'n', the order of the error from the log-log plot
        rate_h = np.polyfit(
            np.log(delta_x), np.log(l2errors_h[:, i]), 1
        )[0]


        plt.loglog(
            delta_x, l2errors_h[:, i],
            color=cols[i],
            label=f"{scheme.__name__} (n={rate_h:.2f})"
        )

    plt.ylim(yLim)
    plt.legend(fontsize=13)
    plt.xlabel(r'$\Delta x$', fontsize=13)
    ax = plt.gca()
    ax.xaxis.set_major_locator(LogLocator(base=10))
    ax.xaxis.set_major_formatter(LogFormatterMathtext(base=10))
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    plt.ylabel(r'$\ell_2$ error in $h$', fontsize=13)

    os.makedirs("plots", exist_ok=True)
    plt.savefig("plots/" + outFile)
    plt.close()

    return None