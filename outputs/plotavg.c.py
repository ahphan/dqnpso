import csv
import matplotlib.pyplot as plt
import os
x = []
y = []
x1 = []
y1 = []
x3 = []
y3 = []
index = 4

count = 1
file = '/Users/ashleyphan/PycharmProjects/psosumo/experiments/outputs/2way-single-intersection/qlearning/qltest_conn' + str(0) +'_run'+ str(0) + '.csv'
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
            y.append(row[index])

count = 1
file = '/Users/ashleyphan/PycharmProjects/psosumo/experiments/outputs/2way-single-intersection/fixedtest__conn' + str(0) +'_run'+ str(0) + '.csv'
with open(file,'r') as File: #q-learning
    lines = csv.reader(File, delimiter = ',')
        #next(lines)
    for row in lines:
        if count == 1:
            header = row[index]
            count = count + 1
        else:
                #print(row)
            x1.append(row[0])
            y1.append(row[index])

count = 1
file = '/Users/ashleyphan/PycharmProjects/psosumo/experiments/outputs/2way-single-intersection/maxqpso/testMAXQPSO__conn' + str(0) +'_run'+ str(0) + '.csv'
with open(file,'r') as File: #maxqpso
    lines = csv.reader(File, delimiter = ',')
        #next(lines)
    for row in lines:
        if count == 1:
            header = row[index]
            count = count + 1
        else:
                #print(row)
            x3.append(row[0])
            y3.append(row[index])


for i in range(1,10):
    count = 1
    file = '/Users/ashleyphan/PycharmProjects/psosumo/experiments/outputs/2way-single-intersection/qlearning/qltest_conn' + str(i) +'_run'+ str(i) + '.csv'
    with open(file, 'r') as File:  # q-learning
        lines = csv.reader(File, delimiter=',')
        # next(lines)
        for l in range(1,len(y)):
            for row in lines:
                print(row)
                if count == 1:
                    print(row[index])
                    header = row[index]
                    count = count + 1
                    break
                else:
                    y[l] = float(y[l]) + float(row[index])
                    break

for l in range(1,len(y)):
    #print(y[l])
    y[l] = float(y[l])/10


for i in range(1,10):
    count = 1
    file = '/Users/ashleyphan/PycharmProjects/psosumo/experiments/outputs/2way-single-intersection/fixedtest__conn' + str(i) +'_run'+ str(i) + '.csv'
    with open(file, 'r') as File:  # q-learning
        lines = csv.reader(File, delimiter=',')
        # next(lines)
        for l in range(1,len(y1)):
            for row in lines:
                print(row)
                if count == 1:
                    print(row[index])
                    header = row[index]
                    count = count + 1
                    break
                else:
                    y1[l] = float(y1[l]) + float(row[index])
                    break

for l in range(1,len(y1)):
    #print(y[l])
    y1[l] = float(y1[l])/10

for i in range(1,10):
    count = 1
    file = '/Users/ashleyphan/PycharmProjects/psosumo/experiments/outputs/2way-single-intersection/maxqpso/testMAXQPSO__conn' + str(i) +'_run'+ str(i) + '.csv'
    with open(file, 'r') as File:  # q-learning
        lines = csv.reader(File, delimiter=',')
        for l in range(1,len(y3)):
            for row in lines:
                if count == 1:
                    header = row[index]
                    count = count + 1
                    break
                else:
                    y3[l] = float(y3[l]) + float(row[index])
                    break

for l in range(1,len(y3)):
    #print(y[l])
    y3[l] = float(y3[l])/10

n = 1
y = [float(num) for num in y]
#print(sum(y[1:3]))
out = [sum(y[i:i+n])//n for i in range(0,len(y),n)]
#print(out)
x = [float(num) for num in x]
t = [x[i] for i in range(0,len(x),n)]

y1 = [float(num) for num in y1]
#print(sum(y[1:3]))
out1 = [sum(y1[i:i+n])//n for i in range(0,len(y1),n)]
#print(out)
x1 = [float(num) for num in x1]
t1 = [x1[i] for i in range(0,len(x1),n)]

y3 = [float(num) for num in y3]
#print(sum(y[1:3]))
out3 = [sum(y3[i:i+n])//n for i in range(0,len(y3),n)]
#print(out)
x3 = [float(num) for num in x3]
t3 = [x3[i] for i in range(0,len(x3),n)]

plt.plot(t1,out1) #fixed
plt.plot(t,out) #qlearning
plt.plot(t3,out3) #MAXQPSO
plt.legend(["Fixed Agent","Q-learning Agent","QLPSO Agent", "MAXQPSO Agent"])
plt.xlabel('Timestep (s)')
plt.ylabel(header)
plt.show()