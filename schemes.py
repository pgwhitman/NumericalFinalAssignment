#Schemes for solving the shallow water equations

import numpy as np
import matplotlib.pyplot as plt
import numpy.linalg as la
from helpers import forcing


#Scheme to solve the shallow water equations using a co-located grid 
def colocate(h, u, H, g, dx, dt, alpha=0.5, t=0.0, A=0.0, omega=0.1, j0=None,) -> None:
    '''
    Advances the linearised one-dimensional shallow water equations
    by one timestep using a forward-backward scheme on a co-located grid.

    Parameters
    ----------
    h : array
        Height perturbation at the grid points.
    u : array
        Velocity at the grid points.
    H : float
        Mean fluid height.
    g : float
        Gravitational acceleration.
    dx : float
        Spatial grid spacing.
    dt : float
        Timestep size.
    alpha : float
        Implicit weighting parameter (unused by this scheme).
        Defaults to 0.5.
    t : float
        Current simulation time.
    A : float
        Amplitude of the optional sinusoidal forcing.
        A value of zero disables the forcing.
    omega : float
        Angular frequency of the sinusoidal forcing.
    j0 : int or None
        Grid index at which the forcing is applied. If None, the
        forcing is applied at the midpoint of the grid.

    Returns
    -------
    None
        Updates the height and velocity arrays in place.
    '''
    nx = len(h)
    
    # Only calculate forcing if A is nonzero
    if A != 0.0:
        if j0 is None:
            j0 = nx // 2
        S = forcing(nx, t + dt/2, A, omega, j0)
    
    #Calculate h first
    for i in range(nx):
        h[i] = h[i] - H*dt/(2*dx) * (u[(i+1)%nx] - u[(i-1)%nx])
        if A != 0.0:
            h[i] += dt*S[i]
    #Then calculate u
    for i in range(nx):
        u[i] = u[i] - g*dt/(2*dx) * (h[(i+1)%nx] - h[(i-1)%nx])
    #Return nothing
    return None

#Scheme to solve the shallow water equations using a staggered grid
def stagger(h, u, H, g, dx, dt, alpha=0.5, t=0.0, A=0.0, omega=0.1, j0=None):
    '''
    Advances the linearised one-dimensional shallow water equations
    by one timestep using a forward-backward scheme on a staggered grid.
    Index so u[i] = u(i+1/2) 

    Parameters
    ----------
    h : array
        Height perturbation at cell centres.
    u : array
        Velocity at cell interfaces, with u[i] located at x[i+1/2].
    H : float
        Mean fluid height.
    g : float
        Gravitational acceleration.
    dx : float
        Spatial grid spacing.
    dt : float
        Timestep size.
    alpha : float
        Implicit weighting parameter (unused by this scheme).
        Defaults to 0.5.
    t : float
        Current simulation time.
    A : float
        Amplitude of the optional sinusoidal forcing.
        A value of zero disables the forcing.
    omega : float
        Angular frequency of the sinusoidal forcing.
    j0 : int or None
        Grid index at which the forcing is applied. If None, the
        forcing is applied at the midpoint of the grid.

    Returns
    -------
    None
        Updates the height and velocity arrays in place.
    '''
    #Arrays are still the same length, index so u[i] = u(i+1/2) 
    nx = len(h)

    # Only calculate forcing if A is nonzero
    if A != 0.0:
        if j0 is None:
            j0 = nx // 2
        S = forcing(nx, t + dt/2, A, omega, j0)

    #Calculate h first
    for i in range(nx):
        h[i] = h[i] - (H*dt/dx) * (u[(i)] - u[(i-1)%nx])
        if A != 0.0:
            h[i] += dt*S[i]
    #Then calculate u
    for i in range(nx):
        u[i] = u[i] - (g*dt/dx) * (h[(i+1)%nx] - h[(i)])
    #Return nothing
    return None


def semi_implicit(h, u, H, g, dx, dt, alpha=0.5):
    '''
    Advances the linearised one-dimensional shallow water equations
    by one timestep using a semi-implicit scheme on a staggered grid.

    Parameters
    ----------
    h : array
        Height perturbation at cell centres.
    u : array
        Velocity at cell interfaces, with u[i] located at x[i+1/2].
    H : float
        Mean fluid height.
    g : float
        Gravitational acceleration.
    dx : float
        Spatial grid spacing.
    dt : float
        Timestep size.
    alpha : float
        Implicit weighting parameter controlling the balance between
        explicit and implicit contributions. alpha = 0.5 corresponds
        to Crank-Nicolson time weighting.

    Returns
    -------
    None
        Updates the height and velocity arrays in place.
    '''
    nx = len(h)

    # Courant number squared
    C2 = g * H * (dt / dx)**2

    # Construct implicit matrix
    M = (1 + 2 * alpha**2 * C2) * np.eye(nx)
    M -= alpha**2 * C2 * np.eye(nx, k=1)
    M -= alpha**2 * C2 * np.eye(nx, k=-1)

    # Periodic boundary conditions
    M[0, -1] = -alpha**2 * C2
    M[-1, 0] = -alpha**2 * C2

    # Explicit part of u
    u_star = u - (1 - alpha) * g * dt / dx * (
        np.roll(h, -1) - h
    )

    # RHS of implicit height equation
    h_star = h - H * dt / dx * (
        (1 - alpha) * (u - np.roll(u, 1))
        + alpha * (u_star - np.roll(u_star, 1))
    )

    # Implicit height update
    h_new = la.solve(M, h_star)

    # Back-substitute to update velocity
    u_new = u_star - alpha * g * dt / dx * (
        np.roll(h_new, -1) - h_new
    )

    h[:] = h_new
    u[:] = u_new
    return None