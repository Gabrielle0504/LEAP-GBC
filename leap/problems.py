import torch
import numpy as np


class BaseProblem:
    """Shared tensor/device utilities for all benchmark definitions."""

    def _prepare_input(self, x: torch.Tensor) -> torch.Tensor:
        """Keep bounds on the same device as the evaluated decision tensor."""
        self.lbound = self.lbound.to(device=x.device)
        self.ubound = self.ubound.to(device=x.device)
        return x

    @staticmethod
    def _constraint_violation(*constraints: torch.Tensor) -> torch.Tensor:
        """Aggregate positive constraint violations with one consistent dtype."""
        values = torch.stack(constraints).to(dtype=torch.float64)
        return torch.clamp(-values, min=0.0).sum(dim=0).to(dtype=torch.float32)

def get_problem(name, *args, **kwargs):
    name = name.lower()

    PROBLEM = {
        're21': RE21,
        're24': RE24,
        're31': RE31,
        're32': RE32,
        're34': RE34,
        're35': RE35,
        're37': RE37,
        're41': RE41,
        're42': RE42,
        're61': RE61,
        're91': RE91,
        'dtlz1': DTLZ1,
        'dtlz2': DTLZ2,
        'dtlz3': DTLZ3,
        'dtlz4': DTLZ4,
        'dtlz5': DTLZ5,
        'dtlz6': DTLZ6,
        'dtlz7': DTLZ7,
 }

    if name not in PROBLEM:
        raise Exception("Problem not found.")

    return PROBLEM[name](*args, **kwargs)


def closest_value(arr, val):
    '''
    Get closest value to val in arr
    '''
    return arr[torch.argmin(torch.abs(arr[:, None] - val), axis=0)]

def div(x1, x2):
    '''
    Divide x1 / x2, return 0 where x2 == 0

    '''
    results = x1 * 0.0
    results[x2 != 0.0] = x1[x2 != 0.0] / x2[x2 != 0.0]

    return results

class RE21(BaseProblem):
    def __init__(self, n_dim = 4):

        F = 10.0
        sigma = 10.0
        tmp_val = F / sigma

        self.n_dim = n_dim
        self.n_obj = 2
        self.lbound = torch.tensor([tmp_val, np.sqrt(2.0) * tmp_val, np.sqrt(2.0) * tmp_val, tmp_val]).float()
        self.ubound = torch.ones(n_dim).float() * 3 * tmp_val
        self.ideal_point = np.array([1237.8414230005742, 0.002761423749158419])
        self.nadir_point = np.array([2886.3695604236013, 0.039999999999998245])


    def evaluate(self, x):

        F = 10.0
        E = 2.0 * 1e5
        L = 200.0

        x = self._prepare_input(x)
        f1 =  L * ((2 * x[:,0]) + np.sqrt(2.0) * x[:,1] + torch.sqrt(x[:,2]) + x[:,3])
        f2 =  ((F * L) / E) * ((2.0 / x[:,0]) + (2.0 * np.sqrt(2.0) / x[:,1]) - (2.0 * np.sqrt(2.0) / x[:,2]) + (2.0 /  x[:,3]))

        f1 = f1
        f2 = f2

        # f = torch.stack([f1, f2], dim = 1)
        objs = torch.stack([f1,f2]).T

        return objs

class RE24(BaseProblem):
    def __init__(self, n_dim = 2):

        self.n_dim = n_dim
        self.n_obj = 2
        self.lbound = torch.ones(n_dim).float() * 0.5
        self.ubound = torch.tensor([4, 50]).float()
        self.nadir_point = [481.608088535, 44.2819047619]

    def evaluate(self, x):

        x = self._prepare_input(x)
        x1 = x[:,0]
        x2 = x[:,1]

        #First original objective function
        f1 = x1 + (120 * x2)

        E = 700000
        sigma_b_max = 700
        tau_max = 450
        delta_max = 1.5
        sigma_k = (E * x1 * x1) / 100
        sigma_b = 4500 / (x1 * x2)
        tau = 1800 / x2
        delta = (56.2 * 10000) / (E * x1 * x2 * x2)

        g1 = 1 - (sigma_b / sigma_b_max)
        g2 = 1 - (tau / tau_max)
        g3 = 1 - (delta / delta_max)
        g4 = 1 - (sigma_b / sigma_k)


        f2 = self._constraint_violation(g1,g2,g3,g4)

        objs = torch.stack([f1,f2]).T

        return objs

class RE31(BaseProblem):
    def __init__(self, n_dim = 3):


        self.n_dim = n_dim
        self.n_obj = 3
        self.lbound = torch.tensor([1e-5, 1e-5, 1]).float()
        self.ubound = torch.tensor([100, 100, 3]).float()
        self.nadir_point = [500.002668442, 8246211.25124, 19359919.7502]

    def evaluate(self, x):

        x = self._prepare_input(x)
        x1 = x[:,0]
        x2 = x[:,1]
        x3 = x[:,2]

        # First original objective function
        f1 = x1 * torch.sqrt(16.0 + (x3 * x3)) + x2 * torch.sqrt(1.0 + x3 * x3)
        # Second original objective function
        #f2 = (20.0 * torch.sqrt(16.0 + (x3 * x3))) / (x3 * x1)
        f2 = div((20.0 * torch.sqrt(16.0 + (x3 * x3))),(x3 * x1))

        # Constraint functions
        g1 = 0.1 - f1
        g2 = 100000.0 - f2
        g3 = 100000 - div( (80.0 * torch.sqrt(1.0 + x3 * x3)) , (x3 * x2))

        f3 = self._constraint_violation(g1,g2,g3)


        objs = torch.stack([f1,f2,f3]).T

        return objs

class RE32(BaseProblem):
    def __init__(self, n_dim = 4):


        self.n_dim = n_dim
        self.n_obj = 3
        self.lbound = torch.tensor([0.125, 0.1, 0.1, 0.125]).float()
        self.ubound = torch.tensor([5, 10, 10, 5]).float()
        self.nadir_point = [37.7831517014, 17561.6, 425062976.628]

    def evaluate(self, x):

        x = self._prepare_input(x)
        x1 = x[:,0]
        x2 = x[:,1]
        x3 = x[:,2]
        x4 = x[:,3]

        P = 6000
        L = 14
        E = 30 * 1e6

        # // deltaMax = 0.25
        G = 12 * 1e6
        tauMax = 13600
        sigmaMax = 30000

        # First original objective function
        f1 = (1.10471 * x1 * x1 * x2) + (0.04811 * x3 * x4) * (14.0 + x2)
        # Second original objective function
        f2 = (4 * P * L * L * L) / (E * x4 * x3 * x3 * x3)

        # Constraint functions
        M = P * (L + (x2 / 2))
        tmpVar = ((x2 * x2) / 4.0) + torch.pow((x1 + x3) / 2.0, 2)
        R = torch.sqrt(tmpVar)
        tmpVar = ((x2 * x2) / 12.0) + torch.pow((x1 + x3) / 2.0, 2)
        J = 2 * np.sqrt(2) * x1 * x2 * tmpVar

        tauDashDash = (M * R) / J
        tauDash = P / (np.sqrt(2) * x1 * x2)
        tmpVar = tauDash * tauDash + ((2 * tauDash * tauDashDash * x2) / (2 * R)) + (tauDashDash * tauDashDash)
        tau = torch.sqrt(tmpVar)
        sigma = (6 * P * L) / (x4 * x3 * x3)
        tmpVar = 4.013 * E * torch.sqrt((x3 * x3 * x4 * x4 * x4 * x4 * x4 * x4) / 36.0) / (L * L)
        tmpVar2 = (x3 / (2 * L)) * np.sqrt(E / (4 * G))
        PC = tmpVar * (1 - tmpVar2)

        g1 = tauMax - tau
        g2 = sigmaMax - sigma
        g3 = x4 - x1
        g4 = PC - P

        f3 = self._constraint_violation(g1,g2,g3,g4)

        objs = torch.stack([f1,f2,f3]).T

        return objs

class RE34(BaseProblem):
    def __init__(self, n_dim = 5):


        self.n_dim = n_dim
        self.n_obj = 3
        self.lbound = torch.tensor([1, 1, 1, 1, 1]).float()
        self.ubound = torch.tensor([3, 3, 3, 3, 3]).float()
        self.nadir_point = [1695.2002035, 10.7454, 0.26399999965]

    def evaluate(self, x):

        x = self._prepare_input(x)
        x1 = x[:,0]
        x2 = x[:,1]
        x3 = x[:,2]
        x4 = x[:,3]
        x5 = x[:,4]

        f1 = 1640.2823 + (2.3573285 * x1) + (2.3220035 * x2) + (4.5688768 * x3) + (7.7213633 * x4) + (4.4559504 * x5)
        f2 = 6.5856 + (1.15 * x1) - (1.0427 * x2) + (0.9738 * x3) + (0.8364 * x4) - (0.3695 * x1 * x4) + (0.0861 * x1 * x5) + (0.3628 * x2 * x4)  - (0.1106 * x1 * x1)  - (0.3437 * x3 * x3) + (0.1764 * x4 * x4)
        f3 = -0.0551 + (0.0181 * x1) + (0.1024 * x2) + (0.0421 * x3) - (0.0073 * x1 * x2) + (0.024 * x2 * x3) - (0.0118 * x2 * x4) - (0.0204 * x3 * x4) - (0.008 * x3 * x5) - (0.0241 * x2 * x2) + (0.0109 * x4 * x4)


        objs = torch.stack([f1,f2,f3]).T

        return objs


class RE35(BaseProblem):
    def __init__(self, n_dim = 7):


        self.n_dim = n_dim
        self.n_obj = 3
        self.lbound = torch.tensor([2.6, 0.7, 17, 7.3, 7.3, 2.9, 5.0 ]).float()
        self.ubound = torch.tensor([3.6, 0.8, 28, 8.3, 8.3, 3.9, 5.5]).float()
        self.nadir_point = [6634.56208, 1695.96387746, 397.358927317]

    def evaluate(self, x):

        x = self._prepare_input(x)
        x1 = x[:,0]
        x2 = x[:,1]
        x3 = torch.round(x[:,2])#x[:,2]
        x4 = x[:,3]
        x5 = x[:,4]
        x6 = x[:,5]
        x7 = x[:,6]


        # First original objective function (weight)
        f1 = 0.7854 * x1 * (x2 * x2) * (((10.0 * x3 * x3) / 3.0) + (14.933 * x3) - 43.0934) - 1.508 * x1 * (x6 * x6 + x7 * x7) + 7.477 * (x6 * x6 * x6 + x7 * x7 * x7) + 0.7854 * (x4 * x6 * x6 + x5 * x7 * x7)

        # Second original objective function (stress)
        tmpVar = torch.pow((745.0 * x4) / (x2 * x3), 2.0)  + 1.69 * 1e7
        f2 =  torch.sqrt(tmpVar) / (0.1 * x6 * x6 * x6)

        # Constraint functions
        g1 = -(1.0 / (x1 * x2 * x2 * x3)) + 1.0 / 27.0
        g2 = -(1.0 / (x1 * x2 * x2 * x3 * x3)) + 1.0 / 397.5
        g3 = -(x4 * x4 * x4) / (x2 * x3 * x6 * x6 * x6 * x6) + 1.0 / 1.93
        g4 = -(x5 * x5 * x5) / (x2 * x3 * x7 * x7 * x7 * x7) + 1.0 / 1.93
        g5 = -(x2 * x3) + 40.0
        g6 = -(x1 / x2) + 12.0
        g7 = -5.0 + (x1 / x2)
        g8 = -1.9 + x4 - 1.5 * x6
        g9 = -1.9 + x5 - 1.1 * x7
        g10 =  -f2 + 1300.0
        tmpVar = torch.pow((745.0 * x5) / (x2 * x3), 2.0) + 1.575 * 1e8
        g11 = -torch.sqrt(tmpVar) / (0.1 * x7 * x7 * x7) + 1100.0

        #g = np.where(g < 0, -g, 0)
        #f3 = g[0] + g[1] + g[2] + g[3] + g[4] + g[5] + g[6] + g[7] + g[8] + g[9] + g[10]

        f3 = self._constraint_violation(g1,g2,g3,g4,g5,g6,g7,g8,g9,g10,g11)


        objs = torch.stack([f1,f2,f3]).T

        return objs


class RE37(BaseProblem):
    def __init__(self, n_dim = 4):


        self.n_dim = n_dim
        self.n_obj = 3
        self.lbound = torch.tensor([0, 0, 0, 0]).float()
        self.ubound = torch.tensor([1, 1, 1, 1]).float()
        self.nadir_point = [0.98949120096, 0.956587924661, 0.987530948586]

    def evaluate(self, x):

        x = self._prepare_input(x)
        xAlpha = x[:,0]
        xHA = x[:,1]
        xOA = x[:,2]
        xOPTT = x[:,3]

        # f1 (TF_max)
        f1 = 0.692 + (0.477 * xAlpha) - (0.687 * xHA) - (0.080 * xOA) - (0.0650 * xOPTT) - (0.167 * xAlpha * xAlpha) - (0.0129 * xHA * xAlpha) + (0.0796 * xHA * xHA) - (0.0634 * xOA * xAlpha) - (0.0257 * xOA * xHA) + (0.0877 * xOA * xOA) - (0.0521 * xOPTT * xAlpha) + (0.00156 * xOPTT * xHA) + (0.00198 * xOPTT * xOA) + (0.0184 * xOPTT * xOPTT)
        # f2 (X_cc)
        f2 = 0.153 - (0.322 * xAlpha) + (0.396 * xHA) + (0.424 * xOA) + (0.0226 * xOPTT) + (0.175 * xAlpha * xAlpha) + (0.0185 * xHA * xAlpha) - (0.0701 * xHA * xHA) - (0.251 * xOA * xAlpha) + (0.179 * xOA * xHA) + (0.0150 * xOA * xOA) + (0.0134 * xOPTT * xAlpha) + (0.0296 * xOPTT * xHA) + (0.0752 * xOPTT * xOA) + (0.0192 * xOPTT * xOPTT)
        # f3 (TT_max)
        f3 = 0.370 - (0.205 * xAlpha) + (0.0307 * xHA) + (0.108 * xOA) + (1.019 * xOPTT) - (0.135 * xAlpha * xAlpha) + (0.0141 * xHA * xAlpha) + (0.0998 * xHA * xHA) + (0.208 * xOA * xAlpha) - (0.0301 * xOA * xHA) - (0.226 * xOA * xOA) + (0.353 * xOPTT * xAlpha) - (0.0497 * xOPTT * xOA) - (0.423 * xOPTT * xOPTT) + (0.202 * xHA * xAlpha * xAlpha) - (0.281 * xOA * xAlpha * xAlpha) - (0.342 * xHA * xHA * xAlpha) - (0.245 * xHA * xHA * xOA) + (0.281 * xOA * xOA * xHA) - (0.184 * xOPTT * xOPTT * xAlpha) - (0.281 * xHA * xAlpha * xOA)


        objs = torch.stack([f1,f2,f3]).T

        return objs

class RE41(BaseProblem):
    def __init__(self, n_dim = 7):
        self.n_dim = n_dim
        self.n_obj = 4
        self.lbound = torch.tensor([0.5, 0.45, 0.5, 0.5, 0.875, 0.4, 0.4]).float()
        self.ubound = torch.tensor([1.5, 1.35, 1.5, 1.5, 2.625, 1.2, 1.2]).float()

    def evaluate(self, x):

        x = self._prepare_input(x)
        x1 = x[:,0]
        x2 = x[:,1]
        x3 = x[:,2]
        x4 = x[:,3]
        x5 = x[:,4]
        x6 = x[:,5]
        x7 = x[:,6]

        # First original objective function
        f1 = 1.98 + 4.9 * x1 + 6.67 * x2 + 6.98 * x3 + 4.01 * x4 + 1.78 * x5 + 0.00001 * x6 + 2.73 * x7
        # Second original objective function
        f2 = 4.72 - 0.5 * x4 - 0.19 * x2 * x3
        # Third original objective function
        Vmbp = 10.58 - 0.674 * x1 * x2 - 0.67275 * x2
        Vfd = 16.45 - 0.489 * x3 * x7 - 0.843 * x5 * x6
        f3 = 0.5 * (Vmbp + Vfd)

        # Constraint functions
        g1 = 1 -(1.16 - 0.3717 * x2 * x4 - 0.0092928 * x3)
        g2 = 0.32 -(0.261 - 0.0159 * x1 * x2 - 0.06486 * x1 -  0.019 * x2 * x7 + 0.0144 * x3 * x5 + 0.0154464 * x6)
        g3 = 0.32 -(0.214 + 0.00817 * x5 - 0.045195 * x1 - 0.0135168 * x1 + 0.03099 * x2 * x6 - 0.018 * x2 * x7  + 0.007176 * x3 + 0.023232 * x3 - 0.00364 * x5 * x6 - 0.018 * x2 * x2)
        g4 = 0.32 -(0.74 - 0.61 * x2 - 0.031296 * x3 - 0.031872 * x7 + 0.227 * x2 * x2)
        g5 = 32 -(28.98 + 3.818 * x3 - 4.2 * x1 * x2 + 1.27296 * x6 - 2.68065 * x7)
        g6 = 32 -(33.86 + 2.95 * x3 - 5.057 * x1 * x2 - 3.795 * x2 - 3.4431 * x7 + 1.45728)
        g7 =  32 -(46.36 - 9.9 * x2 - 4.4505 * x1)
        g8 =  4 - f2
        g9 =  9.9 - Vmbp
        g10 =  15.7 - Vfd

        f4 = self._constraint_violation(g1,g2,g3,g4,g5,g6,g7,g8,g9,g10)

        objs = torch.stack([f1,f2,f3,f4]).T

        return objs


class RE42(BaseProblem):
    def __init__(self, n_dim = 6):
        self.n_dim = n_dim
        self.n_obj = 4
        self.lbound = torch.tensor([150.0, 20.0 , 13.0 , 10.0, 14.0, 0.63]).float()
        self.ubound = torch.tensor([274.32, 32.31, 25.0, 11.71, 18.0, 0.75]).float()

    def evaluate(self, x):

        x = self._prepare_input(x)
        x_L = x[:,0]
        x_B = x[:,1]
        x_D = x[:,2]
        x_T = x[:,3]
        x_Vk = x[:,4]
        x_CB = x[:,5]

        displacement = 1.025 * x_L * x_B * x_T * x_CB
        V = 0.5144 * x_Vk
        g = 9.8065
        Fn = V / torch.pow(g * x_L, 0.5)
        a = (4977.06 * x_CB * x_CB) - (8105.61 * x_CB) + 4456.51
        b = (-10847.2 * x_CB * x_CB) + (12817.0 * x_CB) - 6960.32

        power = (torch.pow(displacement, 2.0/3.0) * torch.pow(x_Vk, 3.0)) / (a + (b * Fn))
        outfit_weight = 1.0 * torch.pow(x_L , 0.8) * torch.pow(x_B , 0.6) * torch.pow(x_D, 0.3) * torch.pow(x_CB, 0.1)
        steel_weight = 0.034 * torch.pow(x_L ,1.7) * torch.pow(x_B ,0.7) * torch.pow(x_D ,0.4) * torch.pow(x_CB ,0.5)
        machinery_weight = 0.17 * torch.pow(power, 0.9)
        light_ship_weight = steel_weight + outfit_weight + machinery_weight

        ship_cost = 1.3 * ((2000.0 * torch.pow(steel_weight, 0.85))  + (3500.0 * outfit_weight) + (2400.0 * torch.pow(power, 0.8)))
        capital_costs = 0.2 * ship_cost

        DWT = displacement - light_ship_weight

        running_costs = 40000.0 * torch.pow(DWT, 0.3)

        round_trip_miles = 5000.0
        sea_days = (round_trip_miles / 24.0) * x_Vk
        handling_rate = 8000.0

        daily_consumption = ((0.19 * power * 24.0) / 1000.0) + 0.2
        fuel_price = 100.0
        fuel_cost = 1.05 * daily_consumption * sea_days * fuel_price
        port_cost = 6.3 * torch.pow(DWT, 0.8)

        fuel_carried = daily_consumption * (sea_days + 5.0)
        miscellaneous_DWT = 2.0 * torch.pow(DWT, 0.5)

        cargo_DWT = DWT - fuel_carried - miscellaneous_DWT
        port_days = 2.0 * ((cargo_DWT / handling_rate) + 0.5)
        RTPA = 350.0 / (sea_days + port_days)

        voyage_costs = (fuel_cost + port_cost) * RTPA
        annual_costs = capital_costs + running_costs + voyage_costs
        annual_cargo = cargo_DWT * RTPA

        f1 = annual_costs / annual_cargo
        f2 = light_ship_weight
        # f_2 is dealt as a minimization problem
        f3 = -annual_cargo

        # Reformulated objective functions
        g1 = (x_L / x_B) - 6.0
        g2 = -(x_L / x_D) + 15.0
        g3 = -(x_L / x_T) + 19.0
        g4 = 0.45 * torch.pow(DWT, 0.31) - x_T
        g5 = 0.7 * x_D + 0.7 - x_T
        g6 = 500000.0 - DWT
        g7 = DWT - 3000.0
        g8 = 0.32 - Fn

        KB = 0.53 * x_T
        BMT = ((0.085 * x_CB - 0.002) * x_B * x_B) / (x_T * x_CB)
        KG = 1.0 + 0.52 * x_D
        g9 = (KB + BMT - KG) - (0.07 * x_B)

        f4 = self._constraint_violation(g1,g2,g3,g4,g5,g6,g7,g8,g9)

        objs = torch.stack([f1,f2,f3,f4]).T

        return objs


class RE61(BaseProblem):
    def __init__(self, n_dim = 3):
        self.n_dim = n_dim
        self.n_obj = 6
        self.lbound = torch.tensor([0.01, 0.01, 0.01]).float()
        self.ubound = torch.tensor([0.45, 0.1, 0.1]).float()

    def evaluate(self, x):

        x = self._prepare_input(x)
        # First original objective function
        f1 = 106780.37 * (x[:,1] + x[:,2]) + 61704.67
        #Second original objective function
        f2 = 3000 * x[:,0]
        # Third original objective function
        f3 = 305700 * 2289 * x[:,1] / np.power(0.06*2289, 0.65)
        # Fourth original objective function
        f4 = 250 * 2289 * torch.exp(-39.75*x[:,1]+9.9*x[:,2]+2.74)
        # Fifth original objective function
        f5 = 25 * (1.39 /(x[:,0]*x[:,1]) + 4940*x[:,2] -80)

        # Constraint functions
        g1 = 1 - (0.00139/(x[:,0]*x[:,1])+4.94*x[:,2]-0.08)
        g2 = 1 - (0.000306/(x[:,0]*x[:,1])+1.082*x[:,2]-0.0986)
        g3 = 50000 - (12.307/(x[:,0]*x[:,1]) + 49408.24*x[:,2]+4051.02)
        g4 = 16000 - (2.098/(x[:,0]*x[:,1])+8046.33*x[:,2]-696.71)
        g5 = 10000 - (2.138/(x[:,0]*x[:,1])+7883.39*x[:,2]-705.04)
        g6 = 2000 - (0.417*x[:,0]*x[:,1] + 1721.26*x[:,2]-136.54)
        g7 = 550 - (0.164/(x[:,0]*x[:,1])+631.13*x[:,2]-54.48)

        f6 = self._constraint_violation(g1,g2,g3,g4,g5,g6,g7)

        objs = torch.stack([f1,f2,f3,f4,f5,f6]).T

        return objs


class RE91(BaseProblem):
    """Deterministic RE91 with the four random inputs fixed at their means."""

    def __init__(self):
        self.n_dim = 7
        self.n_obj = 9
        self.lbound = torch.tensor(
            [0.5, 0.45, 0.5, 0.5, 0.875, 0.4, 0.4], dtype=torch.float64
        )
        self.ubound = torch.tensor(
            [1.5, 1.35, 1.5, 1.5, 2.625, 1.2, 1.2], dtype=torch.float64
        )

    def evaluate(self, x):
        x = self._prepare_input(x)
        x1, x2, x3, x4, x5, x6, x7 = x.unbind(dim=1)
        # The means of x10 and x11 are zero, so their terms vanish.
        x8, x9 = 0.345, 0.192
        f1 = 1.98 + 4.9*x1 + 6.67*x2 + 6.98*x3 + 4.01*x4 + 1.75*x5 + 1e-5*x6 + 2.73*x7
        f2 = 1.16 - 0.3717*x2*x4 - 0.484*x3*x9
        f3 = (0.261 - 0.0159*x1*x2 - 0.188*x1*x8 - 0.019*x2*x7 + 0.0144*x3*x5 + 0.08045*x6*x9) / 0.32
        f4 = (
            0.214 + 0.00817*x5 - 0.131*x1*x8 - 0.0704*x1*x9 + 0.03099*x2*x6
            - 0.018*x2*x7 + 0.0208*x3*x8 + 0.121*x3*x9 - 0.00364*x5*x6 - 0.018*x2.square()
        ) / 0.32
        f5 = (0.74 - 0.61*x2 - 0.163*x3*x8 - 0.166*x7*x9 + 0.227*x2.square()) / 0.32
        f6a = 28.98 + 3.818*x3 - 4.2*x1*x2 + 6.63*x6*x9 - 7.77*x7*x8
        f6b = 33.86 + 2.95*x3 - 5.057*x1*x2 - 11*x2*x8 - 9.98*x7*x8 + 22*x8*x9
        f6c = 46.36 - 9.9*x2 - 12.9*x1*x8
        f6 = (f6a + f6b + f6c) / 96
        f7 = (4.72 - 0.5*x4 - 0.19*x2*x3) / 4.0
        f8 = (10.58 - 0.674*x1*x2 - 1.95*x2*x8) / 9.9
        f9 = (16.45 - 0.489*x3*x7 - 0.843*x5*x6) / 15.7
        return torch.stack((f1, f2, f3, f4, f5, f6, f7, f8, f9), dim=1).clamp_min(0.0)


def _default_dtlz_dimension(n_obj, three_objective_dimension):
    """Keep the existing three-objective defaults while scaling M objectives."""
    if n_obj < 2:
        raise ValueError("DTLZ problems require at least two objectives.")
    return three_objective_dimension + (n_obj - 3)


def _dtlz_spherical_objectives(x, g, n_obj, alpha=1.0):
    """Build the shared DTLZ2/3/4 hyperspherical objective mapping."""
    theta = x[:, :n_obj - 1] ** alpha * (np.pi / 2)
    values = []
    scale = 1 + g
    for objective in range(n_obj):
        value = scale
        for angle in range(n_obj - objective - 1):
            value = value * torch.cos(theta[:, angle])
        if objective:
            value = value * torch.sin(theta[:, n_obj - objective - 1])
        values.append(value)
    return torch.stack(values, dim=1)


class DTLZ1(BaseProblem):
    def __init__(self, n_obj=3, n_dim=None):
        self.n_obj = n_obj
        self.n_dim = _default_dtlz_dimension(n_obj, 7) if n_dim is None else n_dim
        if self.n_dim < self.n_obj:
            raise ValueError("n_dim must be at least n_obj for DTLZ1.")
        self.lbound = torch.zeros(self.n_dim).float()
        self.ubound = torch.ones(self.n_dim).float()
        self.nadir_point = [0.5] * self.n_obj

    def evaluate(self, x):
        x = self._prepare_input(x)
        xm = x[:, self.n_obj - 1:]
        g = 100 * (self.n_dim - self.n_obj + 1 + torch.sum(torch.pow(xm - 0.5, 2) -
                                              torch.cos(20 * np.pi * (xm - 0.5)), dim=1))
        values = []
        for objective in range(self.n_obj):
            value = 0.5 * (1 + g)
            for index in range(self.n_obj - objective - 1):
                value = value * x[:, index]
            if objective:
                value = value * (1 - x[:, self.n_obj - objective - 1])
            values.append(value)
        return torch.stack(values, dim=1)


class DTLZ2(BaseProblem):
    def __init__(self, n_obj=3, n_dim=None):
        self.n_obj = n_obj
        self.n_dim = _default_dtlz_dimension(n_obj, 12) if n_dim is None else n_dim
        if self.n_dim < self.n_obj:
            raise ValueError("n_dim must be at least n_obj for DTLZ2.")
        self.lbound = torch.zeros(self.n_dim).float()
        self.ubound = torch.ones(self.n_dim).float()
        self.nadir_point = [1] * self.n_obj

    def evaluate(self, x):
        x = self._prepare_input(x)
        g = torch.sum((x[:, self.n_obj - 1:] - 0.5) ** 2, dim=1)
        return _dtlz_spherical_objectives(x, g, self.n_obj)

class DTLZ3(BaseProblem):
    def __init__(self, n_obj=3, n_dim=None):
        self.n_obj = n_obj
        self.n_dim = _default_dtlz_dimension(n_obj, 10) if n_dim is None else n_dim
        if self.n_dim < self.n_obj:
            raise ValueError("n_dim must be at least n_obj for DTLZ3.")
        self.lbound = torch.zeros(self.n_dim).float()
        self.ubound = torch.ones(self.n_dim).float()
        self.nadir_point = [1] * self.n_obj

    def evaluate(self, x):
        x = self._prepare_input(x)
        xm = x[:, self.n_obj - 1:]
        g = 100 * (self.n_dim - self.n_obj + 1 + torch.sum(torch.pow(xm - 0.5, 2) -
                                              torch.cos(20 * np.pi * (xm - 0.5)), dim=1))
        return _dtlz_spherical_objectives(x, g, self.n_obj)


class DTLZ4(BaseProblem):
    def __init__(self, n_obj=3, n_dim=None):
        self.n_obj = n_obj
        self.n_dim = _default_dtlz_dimension(n_obj, 10) if n_dim is None else n_dim
        if self.n_dim < self.n_obj:
            raise ValueError("n_dim must be at least n_obj for DTLZ4.")
        self.alpha = 100
        self.lbound = torch.zeros(self.n_dim).float()
        self.ubound = torch.ones(self.n_dim).float()
        self.nadir_point = [1] * self.n_obj

    def evaluate(self, x):
        x = self._prepare_input(x)
        xm = x[:, self.n_obj - 1:]
        g = torch.sum(torch.pow(xm - 0.5, 2), dim=1)
        return _dtlz_spherical_objectives(x, g, self.n_obj, alpha=self.alpha)


class DTLZ5(BaseProblem):
    def __init__(self, n_obj=3, n_dim=None):
        self.n_obj = n_obj
        self.n_dim = _default_dtlz_dimension(n_obj, 10) if n_dim is None else n_dim
        if self.n_dim < self.n_obj:
            raise ValueError("n_dim must be at least n_obj for DTLZ5.")
        self.lbound = torch.zeros(self.n_dim).float()
        self.ubound = torch.ones(self.n_dim).float()

        self.ideal_point = torch.zeros(self.n_obj)
        self.nadir_point = [2.0 ** (-(n_obj - max(i, 1) - 1) / 2.0) for i in range(n_obj)]

    def evaluate(self, x):
        x = self._prepare_input(x)
        n_obj = self.n_obj
        xm = x[:, self.n_obj - 1:]

        g = torch.sum((xm - 0.5) ** 2, dim=1)

        theta = x.new_zeros((len(x), n_obj - 1))
        theta[:, 0] = x[:, 0] * np.pi / 2
        if n_obj > 2:
            theta[:, 1:] = (np.pi / (4 * (1 + g).unsqueeze(1))) * (1 + 2 * g.unsqueeze(1) * x[:, 1:n_obj - 1])

        f = x.new_ones((len(x), n_obj)) * (1 + g).unsqueeze(1)
        for i in range(n_obj):
            for j in range(n_obj - i - 1):
                f[:, i] *= torch.cos(theta[:, j])
            if i != 0:
                f[:, i] *= torch.sin(theta[:, n_obj - i - 1])

        return f


class DTLZ6(BaseProblem):
    def __init__(self, n_obj=3, n_dim=None):
        self.n_obj = n_obj
        self.n_dim = _default_dtlz_dimension(n_obj, 10) if n_dim is None else n_dim
        if self.n_dim < self.n_obj:
            raise ValueError("n_dim must be at least n_obj for DTLZ6.")
        self.lbound = torch.zeros(self.n_dim).float()
        self.ubound = torch.ones(self.n_dim).float()

        self.ideal_point = torch.zeros(self.n_obj)
        self.nadir_point = [2.0 ** (-(n_obj - max(i, 1) - 1) / 2.0) for i in range(n_obj)]
    def evaluate(self, x):
        x = self._prepare_input(x)
        n_obj = self.n_obj

        xm = x[:, n_obj - 1:]
        g = torch.sum(xm ** 0.1, dim=1)

        theta = x.new_zeros((len(x), n_obj - 1))
        theta[:, 0] = x[:, 0] * np.pi / 2
        if n_obj > 2:
            theta[:, 1:] = (np.pi / (4 * (1 + g).unsqueeze(1))) * (1 + 2 * g.unsqueeze(1) * x[:, 1:n_obj - 1])

        f = x.new_ones((len(x), n_obj)) * (1 + g).unsqueeze(1)
        for i in range(n_obj):
            for j in range(n_obj - i - 1):
                f[:, i] *= torch.cos(theta[:, j])
            if i != 0:
                f[:, i] *= torch.sin(theta[:, n_obj - i - 1])

        return f


class DTLZ7(BaseProblem):
    """Benchmark MOP proposed by Deb, Thiele, Laumanns, and Zitzler."""

    def __init__(self, n_obj=3, n_dim=None):
        self.n_obj = n_obj
        # PlatEMO default setting: D = M + 19
        self.n_dim = n_obj + 19 if n_dim is None else n_dim
        self.lbound = torch.zeros(self.n_dim).float()
        self.ubound = torch.ones(self.n_dim).float()
        # Component-wise maximum over the Pareto front:
        # x_i <= 0.859401 (i = 1, ..., M-1) and f_M <= 2M (obtained for g = 0)
        self.nadir_point = [0.859401] * (n_obj - 1) + [2.0 * n_obj]

    def evaluate(self, x):
        x = self._prepare_input(x)
        M = self.n_obj

        # g = 1 + 9 * mean(x_M, ..., x_D)
        g = 1 + 9 * torch.mean(x[:, M - 1:], dim=1)

        # f_1, ..., f_{M-1} = x_1, ..., x_{M-1}
        xp = x[:, :M - 1]

        # f_M = (1 + g) * (M - sum(x_i / (1 + g) * (1 + sin(3 * pi * x_i))))
        h = torch.sum(xp / (1 + g).unsqueeze(1) * (1 + torch.sin(3 * np.pi * xp)), dim=1)
        fM = (1 + g) * (M - h)

        objs = torch.cat([xp, fM.unsqueeze(1)], dim=1)

        return objs
