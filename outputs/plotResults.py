import csv
import matplotlib.pyplot as plt
import os

index = 6
x = []
y = []
x1 = []
y1 = []
path = r"C:\Users\ashle\PycharmProjects\dqnpso"
file = os.path.join(path, r"experiments\outputs\2way-single-intersection\ql_msfc_02082022-203735_conn0_run1.csv")
file2 = os.path.join(path, r"experiments\outputs\2way-single-intersection\fixed_msfc_02062022-183640_conn0_run1.csv")
count = 1
with open(file,'r') as File:
    lines = csv.reader(File, delimiter = ',')
    #next(lines)
    for row in lines:
        if count == 1:
            header = row[index]
            count = count + 1
        else:
            #print(row)
            x.append(row[0])
            y.append(row[index]) #1 for reward #3 for total stopped #4 totalwaittime

with open(file2,'r') as File:
    lines = csv.reader(File, delimiter = ',')
    next(lines)
    for row in lines:
        #print(row)
        x1.append(row[0])
        y1.append(row[index]) # 2 for reward, #3 for total stopped, #4 for total_wait_time


n = 120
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

plt.plot(t1,out1)
plt.plot(t,out)
plt.legend(["Fixed Agent","Q-learning Agent"])
plt.xlabel('Timestep (s)')
plt.ylabel(header)
plt.show()