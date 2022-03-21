import csv
import matplotlib.pyplot as plt
import os

index = 4
x = []
y = []
x1 = []
y1 = []
x2 = []
y2 = []
x3 = []
y3 = []
path = "/Users/ashleyphan/PycharmProjects/psosumo/experiments/outputs/"
file = os.path.join(path,
                    "/Users/ashleyphan/PycharmProjects/psosumo/experiments/outputs/3-intersection/qlearning/deepqlearningtest_03192022-223909_conn1_run1.csv")
file2 = os.path.join(path, r"/Users/ashleyphan/PycharmProjects/psosumo/experiments/outputs/2-intersection/fixedtest_03022022-011617_conn0_run1.csv")

file3 = os.path.join(path,
                     r"/Users/ashleyphan/PycharmProjects/psosumo/experiments/outputs/3-intersection/maxqpso/deepmaxqtest_03202022-024927_conn1_run1.csv")
file4 = os.path.join(path,
                   r"/Users/ashleyphan/PycharmProjects/psosumo/experiments/outputs/3-intersection/maxqpso/deepqlearningtest_03192022-204546_conn0_run1.csv")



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

n = 1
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
#plt.plot(t1,out1) #fixed
#plt.plot(t,out) #qlearning
plt.plot(t2,out2) #qlpso
#plt.plot(t3,out3) #qlpso
plt.legend(["Fixed","Q-Learning","QLPSO", "DMAXQ"])
plt.xlabel('Timestep (s)')
plt.ylabel(header)
plt.show()