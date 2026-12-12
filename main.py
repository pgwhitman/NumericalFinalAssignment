#A script to generate all plots in the report

import numpy as np
import matplotlib.pyplot as plt
import os

from helpers import sinwave, cos_bell, exp_sin
from schemes import colocate, stagger, semi_implicit
from convergence import resolutionErrors
from courant import courantErrors
from dispersion import plot_dispersion
from forcing import plot_forced_response
from basic_solution import plot_solution

# First make sure that the plots folder exists
if not os.path.exists("plots"):
    os.makedirs("plots")

#Plot Solution
print("Generating solution plot...")
plot_solution(
    init=lambda x, L: cos_bell(x, L),
    schemes=[colocate, stagger, semi_implicit],
    outfile="shallow_water_solutions.pdf", 
    nx=40, 
    nt=80,
    endTime=8e6 / np.sqrt(10 * 10e3), 
    H=10e3, 
    g=10.0, 
    xLim=[0, 8e6], 
    yLim=[-1, 1], 
    alpha=0.5)
print("Solution plot complete.\n")


#Courant errors
print("Generating Courant error plot...")
courantErrors(
    init=lambda x, L: cos_bell(x, L),
    schemes=[colocate, stagger, semi_implicit],
    outFile="courant_errors1.pdf",
    nx=np.arange(15, 155, 5),
    nt=50,
    endTime = 8e6 / np.sqrt(10 * 10e3),
    xLim=(0, 8e6),
    H=10e3,
    g=10.0,
    alpha=0.5,
    yLim=(8e-3, 2e0)
)
print("Courant error plot complete.\n")

#Resolution
print("Generating resolution error plot...")
resolutionErrors(
    init=lambda x, L: exp_sin(x, L),
    schemes=[colocate, stagger, semi_implicit],
    outFile="resolution_errors_exp_sin1.pdf",
    nx = [16, 32, 64, 128, 256],
    H=10e3,
    g=10.0,
    endTime=0.25*8e6 / np.sqrt(10 * 10e3),
    xLim=[0, 8e6],
    courant=0.5,
    alpha=0.5
)
print("Resolution error plot complete.\n")

#Forcing
print("Generating forcing comparison...")
plot_forced_response(
    schemes=[colocate, stagger],
    outfile="forcing_comparison.pdf",
    nx=128,
    nt=128,
    endTime= 0.5*8e6 / np.sqrt(10 * 10e3),
    H=10e3,
    g=10.0,
    A=1.0,
    omega=2*np.pi / (8e6 / np.sqrt(10 * 10e3)),
    xLim=(0, 8e6)
)
print("Forcing comparison complete.\n")

#Dispersion
print("Generating dispersion plot...")
plot_dispersion(
    configs = [
    (colocate, False, "Colocated"),
    (stagger, True, "Staggered"),
    (semi_implicit, True, "Semi-implicit")
],
    outFile="dispersion.pdf",
    H=10e3,
    g=10.0,
    courant=0.5,
    alpha=0.5,
)
print("Dispersion plot complete.\n")

print("All report plots generated successfully!")