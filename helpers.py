#Helper functions for solving the shallow water equations

import numpy as np

#Initialise grid scale oscillation
def grid_init(x):
    '''
    Initialises a grid-scale oscillation
    Inputs:
        x : 
    Returns:
        h : 
        u :
    '''
    nx = len(x)
    h = np.zeros(nx)
    u = np.zeros(nx)
    for i in range(nx):
        h[i] = (-1)**i #Check this indexes correctly etc.
    return h, u

