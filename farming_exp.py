import numpy as np
from NewDnsga2 import New_Dnsga2
import matplotlib.pyplot as plt
import sys

# calculates cost for 3 crops (beans, barley, and oats)
def calculate_cost(x_now, x_past):
    # x0 is beans, x1 is barley, x2 is oats
    # beans credit is 10 lbs N/acre

    # yields are in lbs/acre
    # average price of ammonia fertilizer is $1022.50 per ton (.511 per pound)
    
    if np.any(x_now[x_now > 1]):
        sys.exit()

    acres_per_crop = x_now
    cost_alphas = np.array([0.05, 0.035, 0.041])

    yields = np.array([1955.3, 3561.6, 2156.8])

    total = (cost_alphas*acres_per_crop).dot(yields.T)
    total = total - 10*x_past[0]
    if(total < 0):
        total = 0
    return total*.511 # multiply total fertilizer needed by price
    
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
    
# calculates cost for seven crops
def calculate_cost_2(x_now, x_past):
    # x0 is beans, x1 is soybeans, x2 is barley
    # x3 is canola, x4 is wheat, x5 is oats, x6 is millet
    # beans credit is 10 lbs N/acre
    # soybeans credit is 20 lbs N/acre

    # yields are in lbs/acre
    # average price of ammonia fertilizer is $1022.50 per ton (.511 per pound)
    
    if np.any(x_now[x_now > 1]):
        sys.exit()

    acres_per_crop = x_now
    cost_alphas = np.array([0.05, 0, 0.035, 0.065, 0.042, 0.041, 0.035])
    yields = np.array([1955.3, 3036, 3561.6, 1760.5, 2922, 2156.8, 1480])

    total = (cost_alphas*acres_per_crop).dot(yields.T)
    total = total - 10*x_past[0] - 20*x_past[1]
    if(total < 0):
        total = 0
    return total*.511 # multiply total fertilizer needed by price

#  calculates negative of net profit for the seven crops
def crop_profit_2(x_now, x_past):
    # unit prices are measured in dollars per pound

    prices = np.array([0.312, 0.172, 0.118, 0.209, 0.0845, 0.0991, 0.0708])
    yields = np.array([1955.3, 3036, 3561.6, 1760.5, 2922, 2156.8, 1480])

    total = (prices * yields).dot(x_now) - calculate_cost_2(x_now, x_past)
    
    return -total

num_timesteps = 4
num_vars = 3

dnsga = New_Dnsga2(objective_list=[crop_profit,shannon_entropy], constraints=[], 
                 num_vars=num_vars, min_values=([0]*num_vars), max_values=([1]*num_vars), population_size=100, mutation_percent= 0.2, tau_t=10,
                 previous_solution=[0.5,0,0.5], pt=10, nt=num_timesteps, dynamic_type='a')

dnsga2 = New_Dnsga2(objective_list=[crop_profit,shannon_entropy], constraints=[], 
                 num_vars=num_vars, min_values=([0]*num_vars), max_values=([1]*num_vars), population_size=200, mutation_percent= 0.1, tau_t=2000,
                 previous_solution=[0.5,0,0.5], pt=20, nt=num_timesteps, dynamic_type='a')

print("start")
solutions_1, numStepsForConvergence = dnsga.run_newdnsga2()
print("first solution done")
solutions_2 = dnsga2.run_newdnsga2(social=True)

print("solution1: ")
for x in range(len(solutions_1)):
    print(solutions_1[x].solution_dict)

print("solution2: ")
for x in range(len(solutions_2)):
    print(solutions_2[x].solution_dict)

# evaluates and plots the individual objective values of solutions_1
# entries for each time-step are color-coded
for step in range(num_timesteps):
    values = dnsga.sols_evaluate_fitness(round((1/num_timesteps) * step, 5),solutions_1)
    plt.scatter(values[:,0], values[:,1])

# evaluates and plots the social objective values of solutions_2
values = dnsga.sols_evaluate_fitness_social(solutions_2)
plt.scatter(values[:,0]/num_timesteps, values[:,1]/num_timesteps, marker = "*")

plt.xlabel("Negative of Crop Profit")
plt.ylabel("Negative of Shannon Entropy")
plt.title("Pareto Front in Objective Space")

plt.show()
