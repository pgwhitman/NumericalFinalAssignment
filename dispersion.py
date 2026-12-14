#Functions to calculate and plot the numerical dispersion relations for different schemes

import numpy as np
import matplotlib.pyplot as plt
import os

from schemes import colocate, stagger, semi_implicit


def numerical_dispersion(scheme, staggered, H, g, dx, dt, alpha=0.5,
                         N=128):
    '''
    Calculates the numerical dispersion relation for a given numerical
    scheme by analysing the evolution of individual Fourier modes.

    Parameters
    ----------
    scheme : function
        Numerical scheme used to advance the solution by one timestep.
    staggered : bool
        Indicates whether the scheme uses a staggered grid.
    H : float
        Mean fluid height.
    g : float
        Gravitational acceleration.
    dx : float
        Spatial grid spacing.
    dt : float
        Timestep size.
    alpha : float
        Implicit weighting parameter, used by the semi-implicit scheme.
        Defaults to 0.5.
    N : int
        Number of spatial grid points used to calculate the dispersion
        relation. Defaults to 128.

    Returns
    -------
    theta : array
        Dimensionless wavenumbers, given by k*dx.
    omega_dt : array
        Dimensionless numerical angular frequencies, given by omega*dt,
        corresponding to the positive-frequency branch of the numerical
        dispersion relation.
    '''

    # Construct Fourier modes across the range of resolvable wavenumbers.
    # Both height and velocity are considered, as they are coupled in the
    # shallow-water equations and together determine the dispersion relation.

    c = np.sqrt(g * H)
    modes = np.arange(1, N//2 + 1)
    theta = 2 * np.pi * modes / N
    j = np.arange(N)

    # Location of velocity relative to height
    u_offset = 0.5 if staggered else 0.0

    phase_h = np.exp(1j * theta[:, None] * j)
    phase_u = np.exp(1j * theta[:, None] * (j + u_offset))

    omega_dt = np.zeros(len(theta))

    for m in range(len(theta)):
        # Construct the 2x2 amplification matrix by advancing two
        # independent Fourier basis solutions through one timestep.
        A = np.zeros((2, 2), dtype=complex)

        # First basis vector: h Fourier mode, u=0
        h = phase_h[m].copy()
        u = np.zeros(N, dtype=complex)
        scheme(h, u, H, g, dx, dt, alpha)
        A[0, 0] = np.mean(h * np.conj(phase_h[m]))
        A[1, 0] = np.mean(u * np.conj(phase_u[m]))

        # Second basis vector: h=0, u Fourier mode
        h = np.zeros(N, dtype=complex)
        u = phase_u[m].copy()
        scheme(h, u, H, g, dx, dt, alpha)
        A[0, 1] = np.mean(h * np.conj(phase_h[m]))
        A[1, 1] = np.mean(u * np.conj(phase_u[m]))

        # Eigenvalue arguments give the phase shifts per timestep,
        # from which the positive-frequency branch is extracted.
        eigenvalues = np.linalg.eigvals(A)
        angles = np.angle(eigenvalues)

        # Positive-frequency branch
        omega_dt[m] = np.max(angles[angles >= -1e-12])

    return theta, omega_dt


def plot_dispersion(configs, outFile, H, g, courant=0.5,
                    alpha=0.5, dx=1.0, N=128):
    '''
    Calculates and plots the numerical dispersion relations for different
    shallow water schemes, comparing them with the exact continuous
    dispersion relation.

    Parameters
    ----------
    configs : list
        List of tuples containing the numerical scheme function, a boolean
        indicating whether it uses a staggered grid, and its plot label.
    outFile : str
        Filename used to save the resulting plot.
    H : float
        Mean fluid height.
    g : float
        Gravitational acceleration.
    courant : float
        Courant number used to determine the timestep.
    alpha : float
        Implicit weighting parameter for the semi-implicit scheme.
        Defaults to 0.5.
    dx : float
        Spatial grid spacing.
    N : int
        Number of wavenumber values used to calculate the numerical
        dispersion relations.

    Returns
    -------
    None
        Saves a plot comparing the numerical dispersion relations
        with the exact continuous dispersion relation.
    '''

    #Derive parameters
    c = np.sqrt(g * H)
    dt = courant * dx / c

    #Colours
    cols = ['blue', 'orange', 'green', 'cyan', 'magenta',
                'brown', 'purple', 'pink', 'red', 'gray']

    plt.figure(figsize=(8, 5))

    #Calculate numerical dispersion relation for each scheme and plot
    for (scheme, staggered, label), colour in zip(configs, cols):
        theta, omega_dt = numerical_dispersion(
            scheme, staggered, H, g, dx, dt,
            alpha=alpha, N=N
        )

        plt.plot(theta, omega_dt, color=colour, label=label)

    # Exact continuous dispersion relation
    theta_exact = np.linspace(0, np.pi, 200)
    omega_exact = courant * theta_exact

    plt.plot(theta_exact, omega_exact, 'k--', label='Exact')

    #Show grid-scale
    plt.axvline(np.pi, color='gray', linestyle=':', label='Grid scale')

    plt.xlabel(r'$k\Delta x$', fontsize=13)
    plt.ylabel(r'$\omega_{\mathrm{num}}\Delta t$', fontsize=13)
    plt.title(f'Numerical dispersion relation (C={courant})')
    plt.xlim(0, np.pi + 0.1)
    plt.ylim(bottom=0)
    plt.legend(fontsize=13)

    os.makedirs("plots", exist_ok=True)
    plt.tight_layout()
    plt.savefig("plots/" + outFile)

    return None
