#Function to plot the response in the height variable to a periodic forcing at one location

import os
import matplotlib.pyplot as plt
import numpy as np
from schemes import stagger, colocate

def plot_forced_response(schemes, outfile, nx, nt, endTime, H, g,
                        xLim=(0, 8e6), A=1.0, omega=2*np.pi,
                        j0=None, alpha=0.5):
    '''
    Solves the linearised one-dimensional shallow water equations using
    multiple numerical schemes with a localised, time-dependent forcing,
    and plots the resulting height profiles at the final timestep.

    Parameters
    ----------
    schemes : list
        List of numerical scheme functions to be compared.
    outfile : str
        Filename used to save the resulting plot.
    nx : int
        Number of spatial grid points.
    nt : int
        Number of timesteps.
    endTime : float
        Final simulation time.
    H : float
        Mean fluid height.
    g : float
        Gravitational acceleration.
    xLim : tuple
        Lower and upper limits of the spatial domain.
    A : float
        Amplitude of the sinusoidal forcing.
    omega : float
        Angular frequency of the sinusoidal forcing.
    j0 : int or None
        Grid index at which the forcing is applied. If None, the
        forcing is applied at the midpoint of the grid.
    alpha : float
        Implicit weighting parameter passed to the numerical schemes.
        Defaults to 0.5.

    Returns
    -------
    None
        Saves a plot comparing the final height profiles obtained
        using each numerical scheme.
    '''

    #Derive parameters and colours
    cols = ['blue', 'orange', 'green', 'red']
    L = xLim[1] - xLim[0]
    dx = L / nx
    dt = endTime / nt
    c = np.sqrt(g * H)
    C = c * dt / dx

    print(f"Courant number: {C:.4f}")

    #Default forcing location to halfway along domain if not specified
    if j0 is None:
        j0 = nx // 2

    #Initialise x-array
    x = np.linspace(xLim[0], xLim[1], nx, endpoint=False)

    # Store final height profiles
    final_solutions = {}

    for scheme in schemes:
        h = np.zeros(nx)
        u = np.zeros(nx)

        for n in range(nt):
            t = n * dt
            scheme(h, u, H, g, dx, dt, alpha,
                   t=t, A=A, omega=omega, j0=j0)

        final_solutions[scheme.__name__] = h.copy()

    # Plot final solutions
    fig, ax = plt.subplots(figsize=(9, 5))

    for scheme, colour in zip(schemes, cols):
        lw = 2.5 if colour == 'orange' else 1.25
        ax.plot(x, final_solutions[scheme.__name__],
                color=colour, label=scheme.__name__, linewidth=lw)

    ax.axvline(x[j0], color='black', linestyle=':',
               alpha=0.6, label='Forcing location')

    ax.set_xlabel('x', fontsize=13)
    ax.set_ylabel('h', fontsize=13)
    #Title is T_end/2 as we are running to an endtime that is half a revolution
    ax.set_title(f'Response to localised oscillating forcing at $t = T_{{end}}/2$')
    ax.legend(fontsize=13)
    #ax.grid(alpha=0.3)

    fig.tight_layout()
    os.makedirs("plots", exist_ok=True)
    fig.savefig("plots/" + outfile , dpi=300)
    plt.close(fig)