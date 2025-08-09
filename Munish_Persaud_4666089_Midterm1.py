import random
import numpy as np
import matplotlib.pyplot as plt



#arbitrary starting point
x=random.uniform(0.1,100)

#randomly selected learning rates
steps=[]
for i in range(3):
    steps.append(random.uniform(0.1, 0.5))

#x for graph
iterations=100
lossfunc=x**2-2*x+1
gradient=2*x-2


for step in steps:
    #x resets for each learning rate
    x_current=x
    #holds the history of loss func for each iteration for each learning rate
    history=[]

    for i in range(iterations):
        #y for graph
        newloss=x_current**2-2*x_current+1
        history.append(newloss)
        gradient=2*x_current-2
        #keep updating x for 100 iterations per learning rate
        x_current=x_current-step*gradient
    #for each learning rate show graph
    plt.plot(history, label=f'Learning rate = {step:.3f}')


plt.xlabel('Iteration')
plt.ylabel('Loss')
plt.show()

