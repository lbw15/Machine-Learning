import numpy as np

print(np.random.rand(2,2))

print(np.array([5., 4., 2., 3.]))

a = np.arange(10)
print(a.shape[0])

c = a[2:7:1]
c = a[2:7:2]
c = a[3:]

print(np.array([1,2]))


print(np.zeros((2,5)))

print(np.array(([5], 
                [4], 
                [3])))


print(np.arange(6).reshape(-1, 2))