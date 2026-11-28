from RootFinding.extrema_finder import * 
import sympy
from sympy.stats import Normal, sample
import math
from Regression.Regression import Regression

"""
Fit to Ae^{kx}
"""
A, k, c, x, y = symbols('A k c x y')
"""
Perform Exponential Regression Using the ABC from Regression.py
"""
class ExpRegression(Regression):
    def __init__(self, data: list[tuple[int]], coeffs: list[int] = None):
        self.data = data
        self.model = sympy.Eq(y, A * sympy.exp(k * x) + c)
        self.var_to_val = {A: 1, k: 1, c: 1}
        if coeffs is not None:
            self.var_to_val[A] = coeffs[0]
            self.var_to_val[k] = coeffs[1]
            self.var_to_val[c] = coeffs[2]
        self.equation = 0
        for datapoint in self.data:
            self.equation += (datapoint[1] - self.model.evalf(subs={x:datapoint[0]}).rhs) ** 2
    """
    Perform minimization on the equation (y_i - Ae^{k x_i} - c)^2
    Uses fractional approach to tune learning rates and epsilon 
    """
    def regress(self, epochs = 100, update_frequency = 0, learn_rate = None, epsilon = None):
        
        for epoch in range(epochs):
            if learn rate is not None and epsilon is not None:
                #learning rate/epsilon high
                if epoch / 10 < 0.1:
                    self.minimize(lr = learn_rate[0], ep = epsilon[0])
                elif epoch / 10 < 0.5:
                    self.minimize(lr = learn_rate[1], ep = epsilon[1])
                elif epoch / 10 < 0.9:
                    self.minimize(lr = learn_rate[2], epsilon[2])
                else:
                    self.minimize(lr = learn_rate[3], epsilon[3])
            else:
                #learning rate/epsilon high
                if epoch / 10 < 0.1:
                    self.minimize(lr = 1e-6, ep = 1e-3)
                elif epoch / 10 < 0.5:
                    self.minimize(lr = 1e-6, ep = 1e-3)
                elif epoch / 10 < 0.9:
                    self.minimize(lr = 1e-7, ep = 1e-4)
                else:
                    self.minimize(lr = 1e-8, ep = 1e-5)
                
            if update_frequency != 0 and epoch != 0 and epoch % update_frequency == 0:
                SSR = self.compute_SS_res()
                SST = self.compute_SS_tot()
                SSE = SST - SSR
                print(f"Loss: {self.loss()}, SSR: {SSR}, SST: {SST}, SSE: {SSE}, R^2 = {self.compute_R2()}")
                print(f"{A}: {self.var_to_val[A]}, {k}: {self.var_to_val[k]}, {c}: {self.var_to_val[c]}")
        return self.var_to_val