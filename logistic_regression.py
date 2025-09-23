import pandas as pd
import numpy as np
from utils import *
from sympy.physics.vector import * 
import sympy as smp


class LogisticRegression:
    def __init__(self, file_path):
        self.x_train, self.y_train = pd.read_csv(file_path, header=None).values[:, :-1], pd.read_csv(file_path, header=None).values[:, -1]
        self.theta_vals = [0.0] * len(self.x_train[0])
        self.y_sym, self.theta_syms, self.x_syms = smp.symbols('y'), smp.symbols(f'theta0:{len(self.theta_vals)}'), smp.symbols(f'x0:{len(self.x_train[0])}')
        self.theta_vec, self.x_vec = smp.Matrix(self.theta_syms), smp.Matrix(self.x_syms)
        self.hypothesis = 1 / (1 + smp.exp(-(self.theta_vec.dot(self.x_vec))))
        self.theta_vals = [0.0] * len(self.x_train[0])
        self._newtons_method()
        
    def _log_likelihood(self): #sub x adn y into log likelihood to create fucniton of theta
        l = self.y_sym * smp.log(self.hypothesis) + (1 - self.y_sym) * smp.log(1 - self.hypothesis)
        l_sum = 0
        sub_map = {}
        for i in range(len(self.x_train)):
            for k in range(len(self.x_train[i])):
                sub_map[self.x_syms[k]] = self.x_train[i][k]
            sub_map[self.y_sym] = self.y_train[i]
            l_sum+= l.subs(sub_map)
        return l_sum
    
    def _evaluate_matrix(self, matrix): #sub theta into symbolic functions
        theta_map = {self.theta_syms[i]:self.theta_vals[i] for i in range(len(self.theta_vals))}
        return matrix.subs(theta_map).evalf()

    def _newtons_method(self):
        #initialize symbolic fucntions to be evaluated with different values of theta
        l = self._log_likelihood()
        symbolic_hessian_matrix = smp.hessian(l, self.theta_syms)
        symbolic_gradient_vector = smp.Matrix([l]).jacobian(self.theta_syms).T

        #evaluate symbolics to adjust theta
        grad_eval = self._evaluate_matrix(symbolic_gradient_vector)
        hessian_eval = self._evaluate_matrix(symbolic_hessian_matrix).inv()

        #multiply hessian by gradient; make numpy so loop works
        adjustment = np.array((hessian_eval *grad_eval).tolist(), dtype=float).flatten()
        
        while np.linalg.norm(adjustment) > 1e-3: # repeat process 
            self.theta_vals += adjustment
            grad_eval = self._evaluate_matrix(symbolic_gradient_vector) 
            hessian_eval = self._evaluate_matrix(symbolic_hessian_matrix).inv()
            adjustment = np.array((hessian_eval *grad_eval).tolist(), dtype=float).flatten()
        return
    
    def solve(self, features):
        feature_map = {self.x_syms[i]:features[i] for i in range(len(self.x_syms))} 
        return self._evaluate_matrix(self.hypothesis.subs(feature_map))

