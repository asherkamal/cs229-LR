
from logistic_regression import LogisticRegression


test = LogisticRegression('ex2data1.txt')
H = test.inverse_hessian_matrix()
print(H)