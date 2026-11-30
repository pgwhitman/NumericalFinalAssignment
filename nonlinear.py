# Solution of the non−linear shallow water equations using FB with LW on A−grid
import numpy as np
import matplotlib.pyplot as plt
from helpers import hump, initialise
from plotting import plot_initial_conditions
from sw_dataclasses import PhysicalParameters, InitialParameters, NumericalParameters
from update_solution import update_solution, update_solution_c_flux
plt.rcParams.update({'font.size': 20})


def animate_solution(h, u, initial, physical, numerical, update_func):

    H = physical.H
    U = physical.U
    dt = numerical.dt
    nt = numerical.nt
    
    # Set up initial plot
    fig, ax1, ax2, lineh, lineu, time_text = (
        plot_initial_conditions(h, u, physical, initial, numerical))

    # Time-stepping loop
    for it in range(nt):

        # Advance solution
        h, u, c, cg = update_func(h, u, physical, numerical)

        # Update plot
        t = (it + 1)*dt

        time_text.set_text(
            rf'Time = {t:.2f}, '
            rf'$c_g\leq {max(cg):.1f}$, '
            rf'$c_a\leq {max(c):.1f}$'
        )

        lineh.set_ydata(h-H)
        lineu.set_ydata(u-U)

        fig.canvas.draw()
        fig.canvas.flush_events()

    plt.ioff()
    plt.show()

    return h, u

physical = PhysicalParameters()
numerical = NumericalParameters()
initial = InitialParameters()

h, u = initialise(physical, numerical, initial, hump, hump)

h, u = animate_solution(h, u, initial, physical, numerical, update_solution_c_flux)
