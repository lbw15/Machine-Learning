import copy, math
import numpy as np
import matplotlib.pyplot as plt
import time 

X_train = np.array([[2104, 5, 1, 45], [1416, 3, 2, 40], [852, 2, 1, 35]])
Y_train = np.array([[460, 232, 178]])
b_init = 785.1811367994083
w_init = np.array([ 0.39133535, 18.75376741, -53.36032453, -26.42131618])
alpha = 5.0e-7

def predict_single_numpy(x, w, b):
    p = np.dot(x, w)
    p += b
    return p

def compute_cost(x, y, w, b):
    m = x.shape[0]
    f_wb = np.dot(x, w) + b
    cost = (f_wb - y) ** 2
    cost = np.sum(cost) / (2 * m)
    # print(f'cost : {cost}')
    return cost

def compute_gradient(x, y, w, b):
    f_wb = np.dot(x, w) + b
    f_y_w = np.dot((f_wb - y), x)
    # print(f'f_y_w : {f_y_w}')
    f_y_b = f_wb - y
    dj_dw = f_y_w / x.shape[0]
    dj_db = np.sum(f_y_b) / x.shape[0]
    return dj_dw, dj_db

# try L-BFS algorithm
def gradient_descent(x, y, w, b, alpha, num_iter):
    dj_dw_history = np.zeros([10, 4])
    print(f'dj_dw_history : {dj_dw_history}')
    
    history_row = 0
    for i in num_iter:
        dj_dw, dj_db = compute_gradient(x, y, w, b)
        if (dj_dw != NONE):
            dj_dw_history[history_row] = dj_dw
        

    return 


compute_cost(X_train, Y_train, w_init, b_init)
gradient_descent(X_train, Y_train, w_init, b_init, alpha, num_iter= 10000)
# print(compute_gradient(X_train, Y_train, w_init, b_init))
