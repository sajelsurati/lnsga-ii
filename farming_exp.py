import numpy as np
from NewDnsga2 import New_Dnsga2
import matplotlib.pyplot as plt
import sys

# calculates cost for 3 crops (beans, barley, and oats)
def calculate_cost(x_now, x_past):
    # x0 is beans, x1 is barley, x2 is oats
    # beans credit is 10 lbs N/acre

    # yields are in lbs/acre
    # average price of ammonia fertilizer is $1057.50 per ton (.529 per pound)
    
    if np.any(x_now[x_now > 1]):
        sys.exit()

    acres_per_crop = x_now
    cost_alphas = np.array([0.05, 0.035, 0.041])

    yields = np.array([1955.3, 3561.6, 2156.8])

    total = (cost_alphas*acres_per_crop).dot(yields.T)
    total = total - 10*x_past[0]
    if(total < 0):
        total = 0
    return total*.529 # multiply total fertilizer needed by price
    
# calculates negative of net profit for the three crops
def crop_profit(x_now, x_past):
    # unit prices are measured in dollars per pound

    bean_price = 0.312*1955.3*x_now[0]
    barley_price = 0.118*3561.6*x_now[1]
    oat_price = 0.0991*2156.8*x_now[2]
    total = bean_price+barley_price+oat_price - calculate_cost(x_now, x_past)
    return -total

# calculates negative of shannon entropy
def shannon_entropy(x_now, x_past):
    x = np.clip(x_now, 1e-12, 1)
    return np.sum(x*np.log(x))


dnsga = New_Dnsga2(objective_list=[crop_profit], constraints=[], 
                 num_vars=3, min_values=([0]*3), max_values=([1]*3), population_size=10, mutation_percent= .4, tau_t=50,
                 previous_solution=[0,1,0], pt=5, nt=4)
values_1, solutions_1 = dnsga.run_newdnsga2(num_loops = 10)
# for val in values_1:
#     plt.scatter(val[:,0], val[:,1])
# plt.ylim((0,1))
# plt.show()
