import numpy as np

def update_solution(h, u, physical, numerical):
    '''
    Advances the shallow water equations by one time step
    using Lax-Wendroff advection and centred pressure terms.
    '''

    dt = numerical.dt
    dx = numerical.dx
    g = physical.g

    # Advective Courant number at half locations
    c = 0.5*(u + np.roll(u, -1))*dt/dx

    # Gravity wave Courant number
    cg = np.sqrt(g*h)*dt/dx

    # Lax-Wendroff fluxes at half points
    uh = 0.5*(1 + c)*u + 0.5*(1 - c)*np.roll(u, -1)
    hh = 0.5*(1 + c)*h + 0.5*(1 - c)*np.roll(h, -1)

    # Update velocity
    u_new = (u
             - dt*u/dx*(uh - np.roll(uh, 1))
             - 0.5*dt*g/dx*(np.roll(h, -1) - np.roll(h, 1)))

    # Update layer thickness
    h_new = (h
             - dt*u/dx*(hh - np.roll(hh, 1))
             - 0.5*dt*h/dx*(np.roll(u_new, -1) - np.roll(u_new, 1)))

    return h_new, u_new, c, cg


def update_solution_c_flux(h, u, physical, numerical):
    '''
    Advances the nonlinear shallow-water equations by one time step
    using a conservative, staggered C-grid Richtmyer Lax-Wendroff scheme.

    Grid arrangement:
        h[i] : layer thickness at cell centres
        u[i] : velocity at right cell interfaces (i+1/2)

    Returns:
        h_new : updated layer thickness
        u_new : updated velocity
        c     : advective Courant number at interfaces
        cg    : gravity-wave Courant number at interfaces
    '''

    dt = numerical.dt
    dx = numerical.dx
    g = physical.g


    # Initial conserved variables and flux
    h_face = 0.5 * (h + np.roll(h, -1))
    m = h_face * u

    u_center = 0.5 * (u + np.roll(u, 1))
    F = h * u_center**2 + 0.5 * g * h**2

    # Predictor: half time step
    h_half = h - 0.5 * dt/dx * (m - np.roll(m, 1))
    m_half = m - 0.5 * dt/dx * (np.roll(F, -1) - F)

    # Half-time flux
    u_half = m_half / (0.5 * (h_half + np.roll(h_half, -1)))
    u_center_half = 0.5 * (u_half + np.roll(u_half, 1))
    F_half = h_half * u_center_half**2 + 0.5 * g * h_half**2

    # Corrector: full time step
    h_new = h - dt/dx * (m_half - np.roll(m_half, 1))
    m_new = m - dt/dx * (np.roll(F_half, -1) - F_half)

    # Recover velocity
    u_new = m_new / (0.5 * (h_new + np.roll(h_new, -1)))

    # Courant numbers
    c = u * dt/dx
    cg = np.sqrt(g * h_face) * dt/dx

    return h_new, u_new, c, cg

