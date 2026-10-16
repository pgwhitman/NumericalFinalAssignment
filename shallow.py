#Code to solve the shallow water equations and plot the solution

import numpy as np
import matplotlib.pyplot as plt
import os

from schemes import colocate, stagger, implicit
from helpers import grid_init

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
        xLim

    Returns:
        None
    '''
    #Colours for plots
    cols = ['blue', 'orange', 'green', 'cyan', 'magenta', 'brown', 'purple',
            'pink', 'red', 'gray']

    #Derive parameters
    dx = (xLim[1] - xLim[0]) / nx
    dt = endTime/nt
    c = dx/dt
    #Initialise x-array:
    x = np.arange(xLim[0], xLim[1], dx)

    #Initialise figure
    fig, (ax_h, ax_u) = plt.subplots(2, 1, sharex=True)
    #Loop over schemes and over time - schemes outer loop for sure
    for scheme, cols in zip(schemes, cols):
        #Initialise oscillation
        h, u = init(x)
        for t in range(nt):
            scheme(h, u, H, g, c)
        #Plot solution
        ax_h.plot(x, h, cols, label=scheme.__name__)
        ax_u.plot(x, u, cols, label=scheme.__name__)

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

schemes = [colocate, stagger]

plot_solution(lambda x: grid_init(x), schemes, "changename.pdf",nx=40, nt=1600, endTime=1, H=100, g=10, yLim=[-2, 2])
