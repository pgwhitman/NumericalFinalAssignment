import numpy as np
import matplotlib.pyplot as plt

def plot_initial_conditions(h, u, physical, initial, numerical):

    H = physical.H
    U = physical.U
    g = physical.g
    hp = initial.hp
    up = initial.hp
    x = numerical.x
    x_h = numerical.x_h
    
    plt.ion()

    fig, ax1 = plt.subplots(figsize=(16, 9))

    ax1.set_title(rf'$H={H:.1f},\ g={g:.1f},\ U={U:.1f}$')

    # Thickness on left axis
    lineh, = ax1.plot(x_h, h-H, 'b-', label='h-H')
    ax1.set_xlabel('x')
    ax1.set_ylabel('h-H', color='b')
    ax1.tick_params(axis='y', labelcolor='b')

    # Velocity on right axis
    ax2 = ax1.twinx()
    lineu, = ax2.plot(x, u-U, 'r-', label='u-U')
    ax2.set_ylabel('u-U', color='r')
    ax2.tick_params(axis='y', labelcolor='r')

    # Combined legend
    ax1.legend([lineh, lineu],
               [lineh.get_label(), lineu.get_label()])

    # Fixed limits
    uMax = max(0.6*hp/max(H, 1e-6)*np.sqrt(g*H), 1.1*up)
    hMax = max(1.1*hp, 0.6*H*up/max(np.sqrt(g*H), 1e-6))
    hMin = min(-0.1*hp, -hMax)

    ax1.set_ylim(hMin, hMax)
    ax2.set_ylim(-uMax, uMax)

    ax1.axhline(0, color='0.7', linestyle=':')
    ax2.axhline(0, color='0.7', linestyle=':')

    # Time annotation
    time_text = ax1.text(
        0.02, 0.95,
        'Time = 0',
        verticalalignment='top',
        transform=ax1.transAxes,
        bbox=dict(boxstyle='round',
                  facecolor='white',
                  alpha=0.8)
    )

    fig.tight_layout()
    plt.pause(1)

    return fig, ax1, ax2, lineh, lineu, time_text