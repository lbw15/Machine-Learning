import numpy as np
import matplotlib.pyplot as plt


def compute_cost(x, y, w, b):
    m = x.shape[0]
    cost_sum = 0
    for i in range(m):
        w_fb = w * x + b
        cost_sum += (w_fb - y[i]) ** 2
    total_cost_sum = (1/ 2 *m) * cost_sum

    return total_cost_sum

def compute_gradient(x, y, w, b):
    m = x.shape[0]
    dj_dw = 0
    dj_db = 0

    for i in range(m):
        f_wb = w * x[i] + b
        dj_dw_i = (f_wb - y[i]) * x[i]
        dj_db_i = (f_wb - y[i])
        dj_dw += dj_dw_i
        dj_db += dj_db_i
    dj_dw = dj_dw / m
    dj_db = dj_db / m
    
    return dj_dw, dj_db

def gradient_descent(x, y, w_in, b_in, alpha, num_iter):
    b = b_in
    w = w_in
    for i in range(num_iter):
        dj_dw, dj_db = compute_gradient(x, y, w, b)
        b = b - alpha * dj_db
        w = w - alpha * dj_dw
        if i < 10000:
            J_history.append(compute_cost(x, y, w, b))
            P_history.append([w, b])
        if i% math.ceil(num_iter / 10) == 0:
            print(f"Iteration {i:4}: Cost {J_history[-1]:0.2e} ",
                  f"dj_dw: {dj_dw: 0.3e}, dj_db: {dj_db: 0.3e}  ",
                  f"w: {w: 0.3e}, b:{b: 0.5e}")
    return w, b, J_history, P_history
