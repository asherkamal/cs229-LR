import pandas as pd
import numpy as np
from utils import *
from sympy.physics.vector import * 
import sympy as smp


class LogisticRegression:
    def __init__(self, x_train, y_train):
        self.theta_vals = [0.0] * len(x_train[0])
        self.y_sym, self.theta_syms, self.x_syms = smp.symbols('y'), smp.symbols(f'theta0:{len(self.theta_vals)}'), smp.symbols(f'x0:{len(x_train[0])}')
        self.theta_vec, self.x_vec = smp.Matrix(self.theta_syms), smp.Matrix(self.x_syms)
        self.hypothesis = 1 / (1 + smp.exp(-(self.theta_vec.dot(self.x_vec))))
        self.theta_vals = [0.0] * len(x_train[0])
        self._newtons_method(x_train, y_train)
        
    def _log_likelihood(self, x_train, y_train): #sub x adn y into log likelihood to create fucniton of theta
        l = self.y_sym * smp.log(self.hypothesis) + (1 - self.y_sym) * smp.log(1 - self.hypothesis)
        l_sum = 0
        sub_map = {}
        for i in range(len(x_train)):
            for k in range(len(x_train[i])):
                sub_map[self.x_syms[k]] = x_train[i][k]
            sub_map[self.y_sym] = y_train[i]
            l_sum+= l.subs(sub_map)
        return l_sum
    
    def _evaluate_matrix(self, matrix): #sub theta into symbolic functions
        theta_map = {self.theta_syms[i]:self.theta_vals[i] for i in range(len(self.theta_vals))}
        return matrix.subs(theta_map).evalf()

    def _newtons_method(self, x_train, y_train):
        #initialize symbolic fucntions to be evaluated with different values of theta
        l = self._log_likelihood(x_train, y_train)
        symbolic_hessian_matrix = smp.hessian(l, self.theta_syms)
        symbolic_gradient_vector = smp.Matrix([l]).jacobian(self.theta_syms).T

        #evaluate symbolics to adjust theta
        grad_eval = np.array(self._evaluate_matrix(symbolic_gradient_vector), dtype=float).flatten()
        hessian_eval = np.array(self._evaluate_matrix(symbolic_hessian_matrix), dtype=float)
        adjustment = np.linalg.pinv(hessian_eval) @ grad_eval

        
        while np.linalg.norm(adjustment) > 1e-3: # repeat process 
            self.theta_vals += adjustment
            grad_eval = np.array(self._evaluate_matrix(symbolic_gradient_vector), dtype=float).flatten()
            hessian_eval = np.array(self._evaluate_matrix(symbolic_hessian_matrix), dtype=float)
            adjustment = np.linalg.pinv(hessian_eval) @ grad_eval

        return
    
    def solve(self, features):
        feature_map = {self.x_syms[i]:features[i] for i in range(len(self.x_syms))} 
        return self._evaluate_matrix(self.hypothesis.subs(feature_map))

