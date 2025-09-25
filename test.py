
from logistic_regression import LogisticRegression
import pandas as pd

x_train, y_train = pd.read_csv('ex2data1.txt', header = None).values[:65,:-1], pd.read_csv('ex2data1.txt', header = None).values[:65, -1]
print(x_train)
print(y_train)
test = LogisticRegression(x_train, y_train)
print('hola friend')
