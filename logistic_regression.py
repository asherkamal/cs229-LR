import pandas as pd
from utils import *
from sympy.physics.vector import * 
import sympy as smp


class LogisticRegression:
    def __init__(self, file_path):
        self.x_train, self.y_train = pd.read_csv(file_path, header=None).values[:65, :2], pd.read_csv(file_path, header=None).values[:65, 2]
        self.x_test, self.y_test = pd.read_csv(file_path, header=None).values[65:, :2], pd.read_csv(file_path, header=None).values[65:, 2]
        self.theta = [0.0] *len(self.x_train[0])
        

    def sigmoid(self, z):
        return 1 / (1 + smp.exp(-z))

    def inverse_hessian_matrix(self):
        y, theta_syms, x_syms = smp.symbols('y'), smp.symbols(f'theta0:{len(self.theta)}'), smp.symbols(f'x0:{len(self.x_train[0])}')
        theta_vec, x_vec = smp.Matrix(theta_syms), smp.Matrix(x_syms)
        h = self.sigmoid(theta_vec.dot(x_vec))
        l = y * smp.log(h) + (1 - y) * smp.log(1 - h)
        l_sum = 0
        for i in range(len(self.x_train)):
            sub_map = {}
            for k in range(len(self.x_train[i])):
                sub_map[x_syms[k]] = self.x_train[i][k]
                sub_map[y] = self.y_train[i]
                l_sum+= l.subs(sub_map)
        H = smp.hessian(l_sum, theta_syms)
        H_num = H.evalf() 
        return H_num

        
    
    def newton_method(self):
        adjustment = self.inverse_hessian_matrix()
        while adjustment>.1:
            self.theta += adjustment
            adjustment = self.inverse_hessian_matrix()

