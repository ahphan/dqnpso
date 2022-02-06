import csv
import matplotlib.pyplot as plt
import os
x = []
y = []
x1 = []
y1 = []
path = r"C:\Users\ashle\PycharmProjects\dqnpso"
file = os.path.join(path, r"experiments\outputs\2way-single-intersection\ql_msfc_02052022-011114_conn0_run1.csv")
file2 = os.path.join(path, r"experiments\outputs\2way-single-intersection\fixed_msfc_02052022-012108_conn0_run1.csv")
with open(file,'r') as File:
    lines = csv.reader(File, delimiter = ',')
    next(lines)
    for row in lines:
        #print(row)
        x.append(row[0])
        y.append(row[6]) #1 for reward #3 for total stopped #4 totalwaittime

with open(file2,'r') as File:
    lines = csv.reader(File, delimiter = ',')
    next(lines)
    for row in lines:
        #print(row)
        x1.append(row[0])
        y1.append(row[6]) # 2 for reward, #3 for total stopped, #4 for total_wait_time


n = 100
y = [float(num) for num in y]
#print(sum(y[1:3]))
out = [sum(y[i:i+n])//n for i in range(0,len(y),n)]
#print(out)
x = [float(num) for num in x]
t = [x[i] for i in range(0,len(x),n)]

y1 = [float(num) for num in y1]
out1 = [sum(y1[i:i+n])//n for i in range(0,len(y1),n)]
x1 = [float(num) for num in x1]
t1 = [x1[i] for i in range(0,len(x1),n)]

plt.plot(t,out)
plt.plot(t1,out1)
plt.legend(["Q-learning Agent", "Fixed Agent"])
plt.xlabel('Timestep (s)')
plt.ylabel('Fuel Consumption (mpg)')
plt.show()