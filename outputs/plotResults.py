import csv
import matplotlib.pyplot as plt
import os

index = 6
x = []
y = []
x1 = []
y1 = []
x2 = []
y2 = []
x3 = []
y3 = []
x4 = []
y4 = []
path = "/Users/ashleyphan/PycharmProjects/psosumo/experiments/outputs/"
file = os.path.join(path,
                    r"C:\Users\ashle\PycharmProjects\dqnpso\experiments\outputs\plots\plot1\100eps-1000.0-2-inter-qlearningtest_03262022-184529_conn1_run100.csv")
file2 = os.path.join(path, r"C:\Users\ashle\PycharmProjects\dqnpso\experiments\outputs\plots\plot1\50eps-2-inter-QLPSO_swarmsize2_03272022-164501_conn1_run1.csv")

file3 = os.path.join(path,
                     r"C:\Users\ashle\PycharmProjects\dqnpso\experiments\outputs\plots\plot1\1eps-2-interfixedtest_03262022-152203_conn0_run1.csv")
file4 = os.path.join(path,
                   r"C:\Users\ashle\PycharmProjects\dqnpso\experiments\outputs\3-intersection\maxqpso\50eps-1000.0-1-inter-maxqtest_03282022-161646_conn1_run1.csv")
file5 = os.path.join(path,
                   r"C:\Users\ashle\PycharmProjects\dqnpso\experiments\outputs\3-intersection\maxqpso\2eps-1000.0-2-inter-MAXQPSO_03282022-112716_conn1_run1.csv")



count = 1
with open(file,'r') as File: #q-learning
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

with open(file2,'r') as File: #fixed
    lines = csv.reader(File, delimiter = ',')
    next(lines)
    for row in lines:
        #print(row)
        x1.append(row[0])
        y1.append(row[index]) # 2 for reward, #3 for total stopped, #4 for total_wait_time

with open(file3,'r') as File: #qlpso
    lines = csv.reader(File, delimiter = ',')
    next(lines)
    for row in lines:
        #print(row)
        x2.append(row[0])
        y2.append(row[index]) # 2 for reward, #3 for total stopped, #4 for total_wait_time

with open(file4,'r') as File: #qlpso
    lines = csv.reader(File, delimiter = ',')
    next(lines)
    for row in lines:
        #print(row)
        x3.append(row[0])
        y3.append(row[index])

with open(file5,'r') as File: #qlpso
    lines = csv.reader(File, delimiter = ',')
    next(lines)
    for row in lines:
        #print(row)
        x4.append(row[0])
        y4.append(row[index])

n = 20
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

y2 = [float(num) for num in y2]
out2 = [sum(y2[i:i+n])//n for i in range(0,len(y2),n)]
x2 = [float(num) for num in x2]
t2 = [x2[i] for i in range(0,len(x2),n)]


y3 = [float(num) for num in y3]
out3 = [sum(y3[i:i+n])//n for i in range(0,len(y3),n)]
x3 = [float(num) for num in x3]
t3 = [x3[i] for i in range(0,len(x3),n)]
#

y4 = [float(num) for num in y4]
out4 = [sum(y4[i:i+n])//n for i in range(0,len(y4),n)]
x4 = [float(num) for num in x4]
t4 = [x4[i] for i in range(0,len(x4),n)]
#

plt.plot(t,out) #qlearning
plt.plot(t1,out1) #qpso
plt.plot(t2,out2) #fixed
# plt.plot(t3,out3) #maxqpso
# plt.plot(t4,out4) #maxqpso

plt.legend(["Qlearning", "QPSO", "Fixed", "MAXQ","MAXQPSO"])
plt.xlabel('Timestep (s)')
plt.ylabel(header)
plt.show()