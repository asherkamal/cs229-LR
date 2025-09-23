import pandas as pd
from utils import *
from sympy.physics.vector import * 
import sympy as smp


class LogisticRegression:
    def __init__(self, file_path):
        self.x_train, self.y_train = pd.read_csv(file_path, header=None).values[:65, :2], pd.read_csv(file_path, header=None).values[:65, 2]
        self.x_test, self.y_test = pd.read_csv(file_path, header=None).values[65:, :2], pd.read_csv(file_path, header=None).values[65:, 2]
        self.y_sym, self.theta_syms, self.x_syms = smp.symbols('y'), smp.symbols(f'theta0:{len(self.theta)}'), smp.symbols(f'x0:{len(self.x_train[0])}')
        self.theta_vec, self.x_vec = smp.Matrix(self.theta_syms), smp.Matrix(self.x_syms)
        self.theta_vals = [0.0] * len(self.x_train[0])
        
        
    def symbolic_hessian(self):
        hypothesis = 1 / (1 + smp.exp(-(self.theta_vec.dot(self.x_vec))))
        l = self.y * smp.log(hypothesis) + (1 - self.y) * smp.log(1 - hypothesis)
        l_sum = 0
        for i in range(len(self.x_train)):
            sub_map = {}
            for k in range(len(self.x_train[i])):
                sub_map[self.x_syms[k]] = self.x_train[i][k]
                sub_map[self.y] = self.y_train[i]
                l_sum+= l.subs(sub_map)
        return smp.hessian(l_sum, self.theta_syms)
    
    def inverse_evaluated_matrix(self, matrix):
        theta_map = {self.theta_syms[i]:self.theta_vals[i] for i in range(len(self.theta_vals))}
        return matrix.subs(theta_map).evalf().inv()

    def gradient_vector(self):
        
    def newton_method(self):
        h= self.symbolic_hessian()
        adjustment = self.inverse_evaluated_matrix(h)
        while adjustment>.1:
            self.theta_vals += adjustment
            adjustment = self.inverse_evaluated_matrix(h)

