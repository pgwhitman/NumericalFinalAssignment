from dataclasses import dataclass
import numpy as np

@dataclass
class NumericalParameters:

    # Domain and simulation parameters
    L: float = 1.0
    endTime: float = 1.0
    grid_type: str = "C"

    # Resolution parameters
    baseNx: int = 20
    baseNt: int = 80
    resFactor: int = 4

    @property
    def nx(self):
        return self.baseNx*self.resFactor

    @property
    def nt(self):
        return self.baseNt*self.resFactor

    @property
    def dx(self):
        return self.L/self.nx

    @property
    def dt(self):
        return self.endTime/self.nt

    @property
    def x(self):
        return np.arange(0, self.L, self.dx)

    @property
    def x_h(self):
        return np.linspace(self.dx/2, self.L - self.dx/2 ,self.nx) if self.grid_type == "C" else self.x

@dataclass
class PhysicalParameters:
    H: float = 1
    g: float = 1
    U: float = 0.5


@dataclass
class InitialParameters:
    hp: float = 0.1
    up: float = 0.0
    a_h: float = 0.2
    b_h: float = 0.6
    a_u: float = 0.2
    b_u: float = 0.6
