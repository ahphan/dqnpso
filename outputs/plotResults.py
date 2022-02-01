import csv
import matplotlib.pyplot as plt
import os
x = []
y = []
path = r"C:\Users\ashle\PycharmProjects\dqnpso"
file = os.path.join(path, r"sumo_rl\dqnAgent\outputs\2way-single-intersection\dqn_20220201122957_conn0_run0.csv")
with open(file,'r') as File:
    lines = csv.reader(File, delimiter = ',')
    next(lines)
    for row in lines:
        print(row)
        x.append(row[0])
        y.append(row[3]) #totalwaittime

n = 10
y = [float(num) for num in y]
#print(sum(y[1:3]))
out = [sum(y[i:i+n])//n for i in range(0,len(y),n)]
print(out)
x = [float(num) for num in x]
t = [x[i] for i in range(0,len(x),n)]
plt.plot(t,out)
plt.xlabel('Timestep (s)')
plt.ylabel('Total Waiting Time of Vehicles (s)')
plt.show()