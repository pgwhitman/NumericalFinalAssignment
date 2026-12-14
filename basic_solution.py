#Functions to solve and plot the solution of the shallow water equations for different schemes

import numpy as np
import matplotlib.pyplot as plt
from helpers import l2error

def colour_solution(scheme, nt, endTime, nx, L, g, H, init, outfile, alpha=0.5):
    """
    Solves the linearised shallow-water equations using a supplied
    numerical scheme and plots the height profile at each timestep
    using a colour gradient to show the time evolution.

    Parameters
    ----------
    scheme : function
        Numerical scheme, e.g. colocate, stagger or semi_implicit.
    nt : int
        Number of timesteps.
    endTime : float
        Total simulation time.
    nx : int
        Number of spatial grid points.
    L : float
        Length of the spatial domain.
    g : float
        Gravitational acceleration.
    H : float
        Mean fluid height.
    init : function
        Initial condition function, accepting x and L and returning
        the initial height and velocity arrays.
    outfile : str
        Output filename used to save the plot.
    alpha : float
        Implicit weighting parameter, used by the semi-implicit scheme.
        Defaults to 0.5.

    Returns
    -------
    h, u : arrays
        Numerical height and velocity solutions at the final timestep.
    """

    # Numerical parameters
    dx = L / nx
    dt = endTime / nt
    C = np.sqrt(g * H) * dt / dx

    # Grid
    x = np.arange(0, L, dx)

    print(f"Solving using {scheme.__name__}")
    print(f"Courant number: {C:.3f}")

    # Initialise solution
    h, u = init(x, L)

    # Initialise plot
    fig, ax = plt.subplots()

    cols = plt.cm.viridis(np.linspace(0, 1, nt + 1))

    ax.plot(x, h, color="black", label="t = 0")

    # Time integration
    for it in range(nt):
        scheme(h, u, H, g, dx, dt, alpha=alpha)

        #Plot h at each time
        ax.plot(
            x,
            h,
            color=cols[it + 1],
            label=f"t = {(it + 1) * dt:.3f}",
        )

    ax.set_xlabel("x")
    ax.set_ylabel("h")
    ax.set_title(f"{scheme.__name__}, C = {C:.3f}")
    ax.legend()

    plt.tight_layout()
    plt.savefig(f"plots/{outfile}.png")

    return h, u

def plot_solution(init, schemes, outfile, nx, nt, endTime, H, g, xLim = [0, 1], yLim = None, alpha=0.5):
    '''
    Solves the linear shallow water equations using multiple numerical
    schemes and plots a snapshot of the resulting height and velocity
    profiles, alongside the initial analytical solution.

    Parameters
    ----------
    init : function
        Initial condition function, accepting x and L and returning
        the initial height and velocity arrays.
    schemes : list
        List of numerical scheme functions to be compared.
    outfile : str
        Filename used to save the resulting plot.
    nx : int
        Number of spatial grid points.
    nt : int
        Number of time steps.
    endTime : float
        Final simulation time.
    H : float
        Mean fluid height.
    g : float
        Gravitational acceleration.
    xLim : list
        Lower and upper limits of the spatial domain.
    yLim : tuple or None
        Vertical axis limits for the height plot. If None, the limits
        are determined automatically.
    alpha : float
        Weighting parameter for the semi-implicit numerical scheme.
        Defaults to 0.5.

    Returns
    -------
    None
        Saves the comparison plot to the plots directory and prints
        the Courant number and relative L2 error for each scheme.
    '''
    #Colours for plots
    cols = ['blue', 'orange', 'green', 'cyan', 'magenta', 'brown', 'purple',
            'pink', 'red', 'gray']

    #Derive parameters
    L = xLim[1] - xLim[0]
    dx = L / nx
    dt = endTime/nt
    
    #Courant number
    C = np.sqrt(g * H) * dt / dx
    print(f"Courant number: {C:.4f}")
    
    #Initialise x-array:
    x = np.linspace(xLim[0], xLim[1], nx, endpoint=False)

    #Initialise figure
    fig, (ax_h, ax_u) = plt.subplots(2, 1, sharex=True)


    #Plot initial conditions
    ax_h.plot(x, init(x, L)[0], color="black", label="Analytic")
    ax_u.plot(x, init(x, L)[1], color="black", label="Analytic")

    #Loop over schemes and over time
    for scheme, cols in zip(schemes, cols):
        #Initialise oscillation
        h, u = init(x, L)
        for t in range(nt):
            scheme(h, u, H, g, dx, dt, alpha)
        #Plot solution
        ax_h.plot(x, h, cols, label=scheme.__name__)
        ax_u.plot(x + dx/2, u, cols, label=scheme.__name__)
        l2 = l2error(h, init(x, L)[0])
        print(f'{scheme.__name__}: L2 error = {l2:.6e}')

    # Format h plot
    ax_h.set_ylabel('h', fontsize=14)
    ax_h.set_xlim(xLim)
    ax_h.set_ylim(yLim)
    ax_h.legend(fontsize=11, loc='lower right', bbox_to_anchor=(1.0, -0.2))

    # Format u plot
    ax_u.set_xlabel('x', fontsize=14)
    ax_u.set_ylabel('u', fontsize=14)
    ax_u.set_xlim(xLim)

    # Layout and save
    fig.tight_layout()
    fig.savefig("plots/" + outfile)

    return None