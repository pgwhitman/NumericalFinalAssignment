# Solution of the linearised shallow water equations using Crank−Nicolson on a C−grid
import numpy as np
import numpy.linalg as la
import matplotlib.pyplot as plt

# Physical parameters
g = 1; H = 1; L = 1; endTime = 1

# Numerical parameters
nx = 40; nt = 20

#Define initial conditions
def init(x):
    '''
    Initialises h and u
    '''
    h = np.where((x > 0.3) & (x < 0.7), 0.5*(1 - np.cos(2*np.pi*(x - 0.3)/0.4)), 0.)
    u = np.zeros_like(h) # (noting u[j] is at dx*(j+0.5))
    return u, h

#Define matrix M
def periodic_matrix(nx, c, alpha):
    '''
    Defines the matrix with periodic boundary conditions
    '''
    M = (1 + 2 * alpha**2 * c**2) * np.eye(nx) - (alpha**2 * c**2) * np.eye(nx, k=1) - (alpha**2 * c**2) * np.eye(nx, k=-1)
    M[0, -1] = -alpha**2 * c**2; M[-1, 0] = -alpha**2 * c**2 #Check this is right

    return M

#Define propagation fuction
def propagate(u, h, dt, nt, dx, x, H, g, M, alpha, cols):
    '''
    Solves the matrix equation and updates h, u for all time-steps
    '''
    # Loop through time
    for it in range(nt):
        # Explicit part of u
        up = u - dt*g*(1-alpha)/dx*(np.roll(h,-1) - h)
        # RHS of matrix equation
        hp = h - dt*H/dx *((1-alpha) * (u - np.roll(u,1)) + alpha * (up - np.roll(up,1)))
        # Update h, solving the eliptic equation
        h = la.solve(M, hp)
        # Back substitution to update u
        u = up - alpha*dt*g/dx*(np.roll(h,-1) - h)
        # Plot h
        plt.plot(x, h, label=str(it+1), color=cols[it])
        plt.legend()
    return None

def solve(nt, endTime, nx, L, g, H, alpha, init, outfile):
    '''
    Solves and plot the equation
    '''
    #Derive parameters
    dx = L/nx
    dt = endTime/nt
    c = np.sqrt(g*H)*dt/dx # Courant number
    x = np.arange(0, L, dx) # Periodic Grid
    print('Solving SWE with Courant number', c)

    #Colours
    cols = plt.cm.viridis(np.linspace(0, 1, nt))

    #Initialise
    u, h = init(x)

    #Define matrix
    M = periodic_matrix(nx, c, alpha)

    #Initialise plot
    plt.figure
    plt.plot(x, h, 'k', label='0')

    #Evolve in time and plot
    propagate(u, h, dt, nt, dx, x, H, g, M, alpha, cols=cols)
    plt.savefig("plots/" + outfile)
    return None

solve(nt = nt, endTime = endTime, nx = nx, L = L, g = g, H = H, alpha = 0.8, init = init, outfile="demo")