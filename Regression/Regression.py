from sympy import *
from abc import ABC, abstractmethod
from RootFinding.extrema_finder import gradient_descent

x = symbols("x")
class Regression(ABC):
    def __init__(self, data: list[tuple[int]]):
        self.data = data
        self.model = None #sympy expressiion of type of equation looking to fit
        self.var_to_val = None #map from variables to values, not technically coefficients but whatevs
        self.equation = None #actualy equation with data

    """
    Computes Residual Sum of Squares for the given symbol
    """
    def compute_SS_res(self):
        self.SS_res = 0
        found_equation = self.model.subs({k: v for k, v in self.var_to_val.items() if k != x}).rhs
        for i in range(len(self.data)):
            self.SS_res += (self.data[i][1] - found_equation.subs(x, self.data[i][0])) ** 2
        return self.SS_res
        
    """
    Computes total sum of squares
    """
    def compute_SS_tot(self):
        mean = 0
        for i in range(len(self.data)):
            mean += self.data[i][1]
        mean /= len(self.data)
        self.SS_tot = 0
        for j in range(len(self.data)):
            self.SS_tot += (self.data[i][1] - mean) ** 2
        return self.SS_tot

    """
    Computes R^2
    R^2 = 1 model explains the variablity in data
    R^2 =  Model is no better than average
    R^2 < 0 Model is worse than mean line
    """
    def compute_R2(self):
        return 1 - self.compute_SS_res() / self.compute_SS_tot()
    
    
    """
    Performs one batch minimization
    For theta = (a_1, a_2, ...., a_n) does rotating single variable optimization
    """
    def minimize(self, lr = 0.05, ep = 1e-8):
        #Iterate over every variable
        for var, coef in self.var_to_val.items():
            # Substitute everything except var
            partial_equation = self.equation.subs({k: v for k, v in self.var_to_val.items() if k != var})
            new_coef, conc = gradient_descent(partial_equation, var, self.var_to_val[var], lr = lr, epsilon = ep)
            self.var_to_val[var] = new_coef
        

    """
    Computes the loss of the current model
    """
    def loss(self):
        loss = 0
        for datapoint in self.data:
            term = self.equation.subs({k: v for k, v in self.var_to_val.items() if k != x})
            loss += (datapoint[1] - term) ** 2
        return loss

    """
    Pluggs in the unknowns
    """
    def found_equation(self):
        found_equation = self.model
        found_equation = self.model.subs({k: v for k, v in self.var_to_val.items() if k != x})
        return found_equation

    @abstractmethod
    def regress(self):
        pass
