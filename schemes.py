#Schemes for solving the shallow water equations

import numpy as np
import matplotlib.pyplot as plt
import numpy.linalg as la


#Scheme to solve the shallow water equations using a co-located grid 
def colocate(h, u, H, g, dx, dt) -> None:
    '''
    Scheme for solving the linearised shallow water equations in 1D using a co-located grid
    Updates both h and u for 1 time-step
    Inputs:
        h(array):  
        u(array):
        H :
        g : 
    Returns:
        None
    '''
    nx = len(h)
    #Calculate h first
    for i in range(nx):
        h[i] = h[i] - H*dt/(2*dx) * (u[(i+1)%nx] - u[(i-1)%nx])
    #Then calculate u
    for i in range(nx):
        u[i] = u[i] - g*dt/(2*dx) * (h[(i+1)%nx] - h[(i-1)%nx])
    #Return nothing
    return None

#Scheme to solve the shallow water equations using a staggered grid
def stagger(h, u, H, g, dx, dt):
    '''
    Scheme for solving the linearised shallow water equations in 1D using a staggered grid
    Updates both h and u for 1 time-step
    Inputs:
        h(array):
        u(array):
        H :
        g :
        c : dx/dt (may need to rename?)
    Returns:
        None
    '''
    #Arrays are still the same length, index so u[i] = u(i+1/2) 
    nx = len(h)
    #Calculate h first
    for i in range(nx):
        h[i] = h[i] - (H*dt/dx) * (u[(i)] - u[(i-1)%nx])
    #Then calculate u
    for i in range(nx):
        u[i] = u[i] - (g*dt/dx) * (h[(i+1)%nx] - h[(i)])
    #Return nothing
    return None

def implicit(h, u, H, g, dx, dt):
    '''
    Implicit scheme to solve the linearised shallow water equations 
    Updates both h and u for 1 time-step
    '''
    nx = len(h)
    #Need to work out the best way to do this - whether to pass these to the function
    cg = np.sqrt(g*H)*dt/dx

    #Define the nx by nx matrix A
    A = np.zeros([nx, nx])
    for j in range(nx):
        A[(j-1)%nx, j] = -cg**2
        A[j, j] = 1 + 2*cg**2
        A[(j+1)%nx, j] = -cg**2
    #RHS of matrix eq
    RHS = h - H*dt/dx * (u - np.roll(u, 1))
    h_new = la.solve(A, RHS)
    u_new = u - g*dt/dx * (np.roll(h, -1) - h)

    h[:] = h_new
    u[:] = u_new
    return None