#Code to solve the shallow water equations and plot the solution

import numpy as np
import matplotlib.pyplot as plt
import os

from schemes import colocate, stagger, implicit
from helpers import grid_scale_init, cos_bell, l2error

# First make sure that the plots folder exists
if not os.path.exists("plots"):
    os.makedirs("plots")

#
def plot_solution(init, schemes, outfile, nx, nt, endTime, H, g, xLim = [0, 1], yLim = None):
    '''
    Script to solve the shallow water equations for different schemes and plot a snapshot of the solution

    Inputs:
        init
        schemes
        outfile
        nx
        nt
        endTime
        H
        g
        xLim
        yLim

    Returns:
        None
    '''
    #Colours for plots
    cols = ['blue', 'orange', 'green', 'cyan', 'magenta', 'brown', 'purple',
            'pink', 'red', 'gray']

    #Derive parameters
    L = xLim[1] - xLim[0]
    dx = L / nx
    dt = endTime/nt
    #Initialise x-array:
    x = np.arange(xLim[0], xLim[1], dx)

    #Initialise figure
    fig, (ax_h, ax_u) = plt.subplots(2, 1, sharex=True)
    #Loop over schemes and over time - schemes outer loop for sure
    for scheme, cols in zip(schemes, cols):
        #Initialise oscillation
        h, u = init(x, L)
        for t in range(nt):
            scheme(h, u, H, g, dx, dt)
        #Plot solution
        ax_h.plot(x, h, cols, label=scheme.__name__)
        ax_u.plot(x, u, cols, label=scheme.__name__)
        l2 = l2error(h, init(x, L)[0])
        print(scheme.__name__ + ':' + str(l2))

    # Format h plot
    ax_h.set_ylabel('h', fontsize=14)
    ax_h.set_xlim(xLim)
    ax_h.set_ylim(yLim)
    ax_h.legend(fontsize=12)

    # Format u plot
    ax_u.set_xlabel('x', fontsize=14)
    ax_u.set_ylabel('u', fontsize=14)
    ax_u.set_xlim(xLim)
    ax_u.legend(fontsize=12)

    # Layout and save
    fig.tight_layout()
    fig.savefig("plots/" + outfile)

    # plt.xlim(xLim)
    # plt.ylim(yLim)
    # plt.legend(fontsize=14)
    # plt.xlabel('x', fontsize=14)
    # plt.ylabel('h', fontsize=14)
    # plt.savefig("plots/"+outfile)

    return None

#Need to test all of these to make sure work
schemes = [colocate, stagger, implicit]

plot_solution(lambda x, L: cos_bell(x, L), schemes, "changename.pdf", nx=40, nt=80, endTime=25298, H=10e3, g=10, xLim=[0, 8e6], yLim=[-1, 1])


#Need to work out what interesting 'experiments' etc. to do - code is working well I believe 
# so good basis, now just need to think about what we actually want in report.