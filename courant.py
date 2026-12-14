#Function to examine the stability of the schemes at a range of Courant numbers

import numpy as np
import matplotlib.pyplot as plt
from schemes import colocate, stagger, semi_implicit
from helpers import l2error, cos_bell, sinwave, analytic_solution

def courantErrors(
    init,
    schemes,
    outFile,
    nx,
    nt=50,
    endTime=1.0,
    xLim=(0, 1),
    H=1.0,
    g=1.0,
    alpha=0.5,
    yLim=(None, None),
):
    """
    Plot the L2 error against Courant number for different
    linear shallow-water schemes.

    The number of timesteps and end time are held fixed.
    The spatial resolution is varied to change the Courant number.

    Parameters
    ----------
    init : callable
        Initial condition function returning (h, u).
    schemes : list of callable
        Numerical schemes to compare.
    outFile : str
        Output filename.
    nx : array
        Number of spatial grid points to test.
    nt : int
        Number of timesteps.
    endTime : float
        Final simulation time.
    xLim : tuple
        Spatial domain limits.
    H, g : float
        Physical parameters.
    alpha : float
        Implicit weighting parameter.
    yLim : tuple
        Limits for the y-axis.

    Returns
    -------
    None
    """

    # Colours for each scheme
    cols = [
        'blue', 'orange', 'green', 'cyan', 'magenta',
        'brown', 'purple', 'pink', 'red', 'gray'
    ]

    # Initialise arrays
    courant = np.zeros(len(nx))
    l2errors = np.zeros((len(nx), len(schemes)))

    # Physical wave speed
    c = np.sqrt(g * H)
    L = xLim[1] - xLim[0]

    # Fixed timestep
    dt = endTime / nt

    # Loop over spatial resolutions
    for n in range(len(nx)):

        # Derived parameters
        dx = (xLim[1] - xLim[0]) / nx[n]
        x = np.linspace(xLim[0], xLim[1], nx[n], endpoint=False)

        # Courant number
        C = c * dt / dx
        courant[n] = C

        print(f'Courant number = {C:.6f}')

        # Set initial conditions and calculate analytic solution at endtime
        h0, u0 = init(x, xLim[1] - xLim[0])
        h_an, u_an = analytic_solution(x, endTime, L, g, H, init)

        # Loop over schemes
        for i, scheme in enumerate(schemes):

            # Copy initial conditions
            h = h0.copy()
            u = u0.copy()

            # Loop through timesteps
            for t in range(nt):
                scheme(h, u, H, g, dx, dt, alpha=alpha)

            # Calculate L2 error in height
            l2errors[n, i] = l2error(h, h_an)

    # Plot errors against Courant number
    plt.figure()
    for i, scheme in enumerate(schemes):
        plt.semilogy(
            courant,
            l2errors[:, i],
            color=cols[i],
            label=scheme.__name__
        )

    # Theoretical stability limits for explicit schemes
    plt.axvline(1, color='gray', linestyle='--', alpha=0.5)
    plt.axvline(2, color='gray', linestyle=':', alpha=0.5)

    plt.ylim(yLim)
    plt.legend(fontsize=13, loc='upper right')
    plt.xlabel(r'Courant number, $C$', fontsize=13)
    plt.ylabel(r'$\ell_2$ error', fontsize=13)
    plt.tight_layout()
    plt.savefig("plots/" + outFile)

    return None