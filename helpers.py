#Helper functions for solving the shallow water equations

import numpy as np

#Initialise grid scale oscillation
def grid_scale_init(x):
    '''
    Initialises a grid-scale oscillation
    Inputs:
        x (array) : 
    Returns:
        h (array) : 
        u (array) :
    '''
    nx = len(x)
    h = np.zeros(nx)
    u = np.zeros(nx)
    for i in range(nx):
        h[i] = (-1)**i #Check this indexes correctly etc.
    return h, u

def cos_bell(x, L):
    '''
    Initialises a cos bell function between L/3 and 2L/3, zero outside this range
    Inputs
        x (array) :
        L (float) :
    Returns
        h (array) :
        u (array) :
    '''
    nx = len(x)
    h = np.zeros(nx)
    u = np.zeros(nx)
    #Think this needs fixing - check
    h = np.where((x > L/3) & (x < 2*L/3), 0.5 * (
                    1 - np.cos((6*np.pi) * (x - L/3) / L)), 0.)
    return h, u

def l2error(h, h_x):
    '''
    Returns the l2 error norm of phi in comparison to exact solution phiA.
    Parameters:
        phi (1darray): The numerical solution
        phiA (1darray): The analytic solution
    Returns
        l2 (float): The l2 error norm
    '''
    phiError = h - h_x
    l2 = np.sqrt(np.sum(phiError**2)/np.sum(h_x**2))
    return l2

def hump(x, a, b, mean, pert):

    return  mean + pert*np.where((x > a) & (x < b), 0.5*(1 - np.cos(2*np.pi*(x - a)/(b-a))), 0.)

def initialise(physical, numerical, initial, h_func, u_func):
    
    h = h_func(numerical.x, initial.a_h, initial.b_h, physical.H, initial.hp)

    u = u_func(numerical.x, initial.a_u, initial.b_u, physical.U, initial.up)

    return h, u