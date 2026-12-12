#Helper functions for solving the shallow water equations

import numpy as np

#Initialise grid scale oscillation
def grid_scale_init(x):
    '''
    Initialises a grid-scale oscillation in the height field with zero velocity.

    Parameters
    ----------
    x : array
        Spatial grid points.

    Returns
    -------
    h, u : arrays
        Initial height perturbation, alternating between -1 and 1 at
        successive grid points, and zero initial velocity.
    '''
    nx = len(x)
    h = np.zeros(nx)
    u = np.zeros(nx)
    for i in range(nx):
        h[i] = (-1)**i
    return h, u


def l2error(h, h_x):
    '''
    Calculates the relative L2 error norm of a numerical solution
    compared to an analytical solution.

    Parameters
    ----------
    h : array
        Numerical solution.
    h_x : array
        Analytical solution.

    Returns
    -------
    l2 : float
        Relative L2 error norm, normalised by the L2 norm of the
        analytical solution.
    '''
    phiError = h - h_x
    l2 = np.sqrt(np.sum(phiError**2)/np.sum(h_x**2))
    return l2

def hump(x, a, b, mean, pert):
    '''
    Creates a cosine-shaped hump over a constant background state.

    Parameters
    ----------
    x : array
        Spatial coordinates.
    a : float
        Start position of the hump.
    b : float
        End position of the hump.
    mean : float
        Background state.
    pert : float
        Amplitude of the perturbation above the background state.

    Returns
    -------
    array
        Spatial profile containing a cosine-shaped perturbation
        between a and b, and the background state elsewhere.
    '''

    return  mean + pert*np.where((x > a) & (x < b), 0.5*(1 - np.cos(2*np.pi*(x - a)/(b-a))), 0.)

def cos_bell(x, L):
    '''
    Initialises a cosine bell-shaped height perturbation with zero velocity.

    Parameters
    ----------
    x : array
        Spatial coordinates.
    L : float
        Length of the spatial domain.

    Returns
    -------
    h, u : arrays
        Initial height perturbation and velocity, respectively.
    '''
    h = hump(x, L/3, 2*L/3, 0.0, 1.0)
    u = np.zeros_like(x)
    return h, u

def sinwave(x, L):
    '''
    Initialises a single sinusoidal height perturbation over the domain
    with zero velocity.

    Parameters
    ----------
    x : array
        Spatial coordinates.
    L : float
        Length of the spatial domain.

    Returns
    -------
    h, u : arrays
        Initial sinusoidal height profile given by sin(2*pi*x/L)
        and zero initial velocity.
    '''
    h = np.sin(2 * np.pi * x/L)
    u = np.zeros_like(h)
    return h, u 

def exp_sin(x, L):
    '''
    Initialises an exponentially transformed sinusoidal height profile
    with zero velocity.

    Parameters
    ----------
    x : array
        Spatial coordinates.
    L : float
        Length of the spatial domain.

    Returns
    -------
    h, u : arrays
        Initial height profile given by exp(sin(2*pi*x/L)) and
        zero initial velocity.
    '''

    h = np.exp(np.sin(2 * np.pi * x/L))
    u = np.zeros_like(h)
    return h, u

def analytic_solution(x, t, L, g, H, h_func):
    '''
    Calculates the analytical solution of the linear shallow water
    equations for zero initial velocity and periodic boundary conditions.

    Parameters
    ----------
    x : array
        Spatial coordinates.
    t : float
        Time.
    L : float
        Domain length.
    H : float
        Mean fluid height
    g : float
        Gravitational constant
    h_func : function
        Initial height function, accepting x and L.

    Returns
    -------
    h, u : arrays
        Analytical height and velocity.
    '''

    c = np.sqrt(g * H)

    # Evaluate initial height at the two travelling wave positions
    h_minus, _ = h_func(np.mod(x - c*t, L), L)
    h_plus, _ = h_func(np.mod(x + c*t, L), L)

    # Analytical solution
    h = 0.5 * (h_minus + h_plus)
    u = g / (2*c) * (h_minus - h_plus)

    return h, u

def forcing(nx, t, A, omega, j0):
    '''
    Calculates a time-dependent forcing term applied at a single grid point.

    Parameters
    ----------
    nx : int
        Number of spatial grid points.
    t : float
        Time.
    A : float
        Amplitude of the forcing.
    omega : float
        Angular frequency of the forcing.
    j0 : int
        Grid index at which the forcing is applied.

    Returns
    -------
    S : array
        Forcing array of length nx, with a sinusoidal forcing at index j0
        and zero elsewhere.
    '''
    S = np.zeros(nx)
    S[j0] = A * np.sin(omega * t)
    return S