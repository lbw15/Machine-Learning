import copy, math
import numpy as np
import matplotlib.pyplot as plt
import time 

X_train = np.array([[2104, 5, 1, 45], [1416, 3, 2, 40], [852, 2, 1, 35]])
Y_train = np.array([[460, 232, 178]])
b_init = 785.1811367994083
w_init = np.array([[0.39133535, 18.75376741, -53.36032453, -26.42131618]])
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

def compute_second_derivate(x, w):
    m = x.shape[0]
    ddj_dw = (1 / m) * sum(x**2)

    return

# try L-BFS algorithm
# try not give a specific alpha
def gradient_descent(x, y, w, b, k, max_iter):
    history = np.zeros([k, 2])
    for iteration in range(max_iter):
        dj_dw, dj_db = compute_gradient(x, y, w, b)
        d = - (dj_dw / dj_dw)
        alpha = 0.01
        num = 0
        while(compute_cost(x, y, w + d * alpha, b) > compute_cost(x, y, w, b)):
            s = d * alpha
            w_new = w + s
            history[num][0] = s
            history[num][1] = compute_cost(x, y, w_new, b)
            if (num < 1):
                num += 1
                continue
            partial_second_at_point = s / (history[num][1] - history[num - 1][1]) 
            if (partial_second_at_point )

    return 


compute_cost(X_train, Y_train, w_init, b_init)
gradient_descent(X_train, Y_train, w_init, b_init, k = 10, max_iter=1000000)
# print(compute_gradient(X_train, Y_train, w_init, b_init))
