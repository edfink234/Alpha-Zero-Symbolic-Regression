from numpy import *;
import matplotlib.pyplot as plt
x0=linspace(0.001, 10, 100)
sech=lambda x: 1/cosh(x)
plt.plot(x0, tanh(x0), label = r"$\tanh(x)$")
#plt.plot(x0, (sin((0.32469060938514793 * tanh((0.881205748104822 * x0)))) * (((-0.001467228885334665 * cos(x0)) + 3.1305959287516707) + (-0.2462174206503303 * sqrt(sech(x0))))), label="SR")
#plt.plot(x0, (((-(x0) + (x0 + 5.363310596266237)) + (sin(sin(x0)) + -5.363310596266905)) * ((-0.006558072966225104 * cos(sqrt(x0))) + -0.18614659197072775)), label="SR")
plt.plot(x0,  (((-(x0) + (x0 + 1.0049496544284633)) + (sin(x0) + -(sqrt(1.009923807926546)))) * (sech(tanh(sin(x0))) + -1.9999999903389865)), label="SR")
plt.legend()
plt.show()
