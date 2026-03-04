                       

       
import numpy as np
import matplotlib.pyplot as plt
import xlsxwriter
import random
import copy
global M
import math
import csv
import time
import pickle
from scipy.stats import beta
from func_timeout import func_set_timeout, FunctionTimedOut
import operator
import os
from collections import Counter
from collections import defaultdict
import gc


         
M = 1000

from mpl_toolkits.mplot3d import Axes3D
start=time.time()     
from collections import Counter
from collections import defaultdict


"作图"
                                                         
def graph(archive):
    x = []
    y = []
    for i in range(len(archive)):
        x.append(archive[i].cost_obj)
        y.append(archive[i].workload_obj)
    plt.scatter(x, y, marker='o', color='red', s=40)
    plt.xlabel('f1')
    plt.ylabel('f2')
    plt.show()
    
def Ultimate_results(model,mo_list):
    cost_total = 0
    workload_average = 0
    workload_list = []
    parcel_workloadlist = []
    for i in mo_list.keys():
        solution = mo_list[i]
        parcel_workload = 0
        for j in solution.route_list:
            parcel_workload += (model.vehCapacity-j.loading)
        parcel_workloadlist.append(parcel_workload)
        print(parcel_workload)
        cost_total = cost_total + solution.cost_obj
        workload_average = workload_average + solution.workload_obj
        workload_list.append(solution.workload_obj)
    workload_average = workload_average/len(mo_list)
    std_deviation = np.std(parcel_workloadlist)
    return cost_total, workload_average, std_deviation

'小规模：regular truck容量（300，700，1000）；数量（4）'
'中规模：regular truck容量（300，700，1000）；数量（12）'
'大规模：regular truck容量（300，700，1000）；数量（20）'
                            
                            
                             



              
"数据结构：菜鸟驿站"
class Client():
    def __init__(self):
        self.id = 0
        self.x_coord = 0
        self.y_coord = 0
        self.demand = 0
        self.customer_dict = {}
        self.et = 0
        self.st = 0
        self.lt = 0
        self.at = 0
        self.bs = 0
        self.neighboors = []
       
"数据结构：消费者"
class Customer():
    def __init__(self):
        self.id = 0
        self.order_dict = {}             
        self.pse = 0                   
        self.peco = 0                
        
"数据结构：车场"
class Depot():
    def __init__(self):
        self.id = 0
        self.x_coord = 0
        self.y_coord = 0
        self.demand = 0
        self.at = 0
        self.bs = 0
        self.st = 0
        self.et = 0
        self.lt = 1000
        self.numbers = 0

"数据结构：路线"
class Route():
    def __init__(self):
        self.route_id = 0
        self.loading = 0
        self.way = []
"数据结构：解"
class Sol():
    def __init__(self):
        self.solution_id = None      
        self.cost_obj = None           
        self.workload_obj= None               
        self.cost_items = []      
        self.route_list = []           
        self.workload_list = []                    
        self.dominationCount = 0

"数据结构：全局参数"
class Model():
    def __init__(self):
        self.model_id = 0
        self.sol_list= []        
        self.archive = []          
        self.best_sol= []        
        self.results = {}                            
        self.client_dict = {}               
        self.vehCapacity = 0
        self.regulartruck_num = 0                    
        self.discount = 0.2         
        self.ratio = 1.2                                    
        self.depot_dict = {}              
        self.driver_dict = {}               
        self.distance_matrix = {}           
        self.deliver_fee = 3         
        self.frequency = 1                  
        self.intensity = 2                         
        self.max_action = 0.25
        self.k = 2

"参数读取"
def readCSVFile(client_file,depot_file, models, mean_customers, random_factor=0):
    global vehCapacity
    influ = 0                      
    frequency = models[1].frequency
    intensity = models[1].intensity
    client_dict = {}
    num_stations = len(client_file)
    with open(client_file,'r') as f:
        client_reader=csv.DictReader(f)
        for row in client_reader:
            client = Client()
            client.id = int(row['id'])
            client.x_coord = float(row['x_coord'])
            client.y_coord = float(row['y_coord'])
            client.demand = 0
            client.et = float(row['et'])
            client.lt = float(row['lt'])            
            customer_num = np.random.randint(mean_customers - 50, mean_customers + 50)
            "使用β分布来生成单个customer连续下单的概率，保证整体而言重复购买率为15%"
            overall_consecutive_purchase_prob = 0.15            
                       
            a = 3         
            b = 17                
                                 
            consecutive_purchase_probs = beta.rvs(a, b, size=customer_num)           
                               
            adjusted_consecutive_purchase_probs = consecutive_purchase_probs * (overall_consecutive_purchase_prob / np.mean(consecutive_purchase_probs))    
            for i in range(1,customer_num+1):
                customer = Customer()
                customer.id = i
                customer.pse = adjusted_consecutive_purchase_probs[i-1]
                                                                   
                client.customer_dict[customer.id] = customer                       
            client_dict[client.id] = client
    for m in range(1,len(models)+1):
        client_dict1 = copy.deepcopy(client_dict)
        models[m].model_id = m
        models[m].client_dict = client_dict1     
                                          
        if m > 0:
            for c in models[m].client_dict:
                client = models[m].client_dict[c]
                client.demand = 0
                                                           
                if intensity == 1:
                    peak_purchase_prob = 0.7
                                 
                    a_f = 5
                    b_f= 1
                elif intensity == 2:
                    peak_purchase_prob = 0.8
                                 
                    a_f = 15
                    b_f = 5
                else:
                    peak_purchase_prob = 0.9
                                 
                    a_f = 100
                    b_f = 2
                    
                offpeak_purchase_prob = 0.32
                low_purchase_prob = 0.16
                if frequency == 1:                 
                    if m != 2 and m != 6 and m != 12 and m != 14:
                                           
                        "使用β分布来生成单个customer在本轮购买下单的概率，保证整体而言购买率为40% (更加均匀的分布)" 
                        overall_purchase_prob = offpeak_purchase_prob+random_factor          
                                     
                        a = 2
                        b = 5
                    else:
                        overall_purchase_prob = peak_purchase_prob+random_factor          
                        a = a_f
                        b = b_f
                    if m == 13 or m == 11 or m == 1 or m == 5:
                        overall_purchase_prob = low_purchase_prob+random_factor                  
                                     
                        a = 3
                        b = 17
                elif frequency == 2:
                    if m != 2 and m != 6 and m != 9 and m != 12 and m != 15:
                        "使用β分布来生成单个customer在本轮购买下单的概率，保证整体而言购买率为40% (更加均匀的分布)" 
                        overall_purchase_prob = offpeak_purchase_prob+random_factor          
                                     
                        a = 2
                        b = 5
                    else:
                        overall_purchase_prob = peak_purchase_prob+random_factor          
                        a = a_f
                        b = b_f
                    if m==1 or m==3 or m==5 or m == 8 or m ==11 or m == 14:
                        overall_purchase_prob = low_purchase_prob+random_factor                  
                                     
                        a = 3
                        b = 17
                else:
                    if m != 2 and m != 4 and m != 6 and m != 9 and m != 12 and m != 15:
                        "使用β分布来生成单个customer在本轮购买下单的概率，保证整体而言购买率为40% (更加均匀的分布)" 
                        overall_purchase_prob = offpeak_purchase_prob+random_factor          
                                     
                        a = 2
                        b = 5
                    else:
                        overall_purchase_prob = peak_purchase_prob+random_factor          
                        a = a_f
                        b = b_f
                    if m == 1 or m ==3 or m==5 or m == 8 or m==11 or m == 14:
                        overall_purchase_prob = low_purchase_prob+random_factor                  
                                     
                        a = 3
                        b = 17
                    
                                   
                purchase_probs = beta.rvs(a, b, size=len(client.customer_dict))           
                                 
                adjusted_purchase_probs = purchase_probs * (overall_purchase_prob / np.mean(purchase_probs))  
             
                for cu in client.customer_dict:
                    customer = client.customer_dict[cu]
                    for p in range(1,len(models)+1):
                        customer.order_dict[p]=0
             
                    if m == 1:
                        order_prob = min(adjusted_purchase_probs[cu-1] + influ*m,1) 
                                                             
                                                     
                        if random.uniform(0, 1) < order_prob:           
                            customer.order_dict[m] = 1                      
                            client.demand = client.demand + 1
                        else:
                            customer.order_dict[m] = 0
                    else: 
                        if customer.order_dict[m-1] == 1:
                            order_prob = min(adjusted_purchase_probs[cu-1] + influ*m + customer.pse,1)                             
                                                                                
                                                             
                            if random.uniform(0, 1) < order_prob:           
                                customer.order_dict[m] = 1
                                client.demand = client.demand + 1
                        else:
                            order_prob = min(adjusted_purchase_probs[cu-1] + influ*m,1) 
                                                                               
                                                         
                            if random.uniform(0, 1) < order_prob:           
                                customer.order_dict[m] = 1
                                client.demand = client.demand + 1
                    client.st = client.demand * 0.1            
                    
  
    with open(depot_file, 'r') as f:
        depot_reader = csv.DictReader(f)
        for row in depot_reader:
            depot = Depot()
            depot.id = row['depot_id']
            depot.x_coord = float(row['x_coord'])
            depot.y_coord = float(row['y_coord'])
            depot.numbers=float(row['number_of_vehicle'])
            depot.lt = float(row['lt'])
            for i in models.values():
                i.depot_dict[depot.id] = depot
            
    for m in range(1,len(models)+1):
        dis(models[m])
        build_neighborhoods(models[m])
        
        
        
def readCSVFile_flex(client_file, depot_file, models, mean_customers, random_factor=0, client_rows=None, depot_rows=None):
    influ = 0
    frequency = models[1].frequency
    intensity = models[1].intensity
    client_dict = {}

                     
    with open(client_file, 'r') as f:
        client_reader = csv.DictReader(f)
        for idx, row in enumerate(client_reader):
            if client_rows is not None and idx >= client_rows:
                break
            client = Client()
            client.id = int(row['id'])
            client.x_coord = float(row['x_coord'])
            client.y_coord = float(row['y_coord'])
            client.demand = 0
            client.et = float(row['et'])
            client.lt = float(row['lt'])
            customer_num = np.random.randint(mean_customers - 5, mean_customers + 5)
            overall_consecutive_purchase_prob = 0.15
            a, b = 3, 17
            consecutive_purchase_probs = beta.rvs(a, b, size=customer_num)
            adjusted_consecutive_purchase_probs = consecutive_purchase_probs * (overall_consecutive_purchase_prob / np.mean(consecutive_purchase_probs))
            for i in range(1, customer_num + 1):
                customer = Customer()
                customer.id = i
                customer.pse = adjusted_consecutive_purchase_probs[i - 1]
                client.customer_dict[customer.id] = customer
            client_dict[client.id] = client

                    
    with open(depot_file, 'r') as f:
        depot_reader = csv.DictReader(f)
        for idx, row in enumerate(depot_reader):
            if depot_rows is not None and idx >= depot_rows:
                break
            depot = Depot()
            depot.id = row['depot_id']
            depot.x_coord = float(row['x_coord'])
            depot.y_coord = float(row['y_coord'])
            depot.numbers = float(row['number_of_vehicle'])
            depot.lt = float(row['lt'])
            for i in models.values():
                i.depot_dict[depot.id] = depot

    for m in range(1,len(models)+1):
        client_dict1 = copy.deepcopy(client_dict)
        models[m].model_id = m
        models[m].client_dict = client_dict1     
                                          
        if m > 0:
            for c in models[m].client_dict:
                client = models[m].client_dict[c]
                client.demand = 0
                                                           
                if intensity == 1:
                    peak_purchase_prob = 0.85
                                 
                    a_f = 5
                    b_f= 1
                elif intensity == 2:
                    peak_purchase_prob = 0.8
                                 
                    a_f = 15
                    b_f = 5
                else:
                    peak_purchase_prob = 0.9
                                 
                    a_f = 100
                    b_f = 2
                    
                offpeak_purchase_prob = 0.25
                low_purchase_prob = 0.08
                if frequency == 1:                 
                    if m != 2 and m != 5:
                        "使用β分布来生成单个customer在本轮购买下单的概率，保证整体而言购买率为40% (更加均匀的分布)" 
                        overall_purchase_prob = offpeak_purchase_prob+random_factor          
                                     
                        a = 2
                        b = 5
                    else:
                        overall_purchase_prob = peak_purchase_prob+random_factor          
                        a = a_f
                        b = b_f
                    if m == 6 or m == 3:
                        overall_purchase_prob = low_purchase_prob+random_factor                  
                                     
                        a = 3
                        b = 17
                    
                                   
                purchase_probs = beta.rvs(a, b, size=len(client.customer_dict))           
                                 
                adjusted_purchase_probs = purchase_probs * (overall_purchase_prob / np.mean(purchase_probs))  
             
                for cu in client.customer_dict:
                    customer = client.customer_dict[cu]
                    for p in range(1,len(models)+1):
                        customer.order_dict[p]=0
             
                    if m == 1:
                        order_prob = min(adjusted_purchase_probs[cu-1] + influ*m,1) 
                                                             
                                                     
                        if random.uniform(0, 1) < order_prob:           
                            customer.order_dict[m] = 1                      
                            client.demand = client.demand + 1
                        else:
                            customer.order_dict[m] = 0
                    else: 
                        if customer.order_dict[m-1] == 1:
                            order_prob = min(adjusted_purchase_probs[cu-1] + influ*m + customer.pse,1)                             
                                                                                
                                                             
                            if random.uniform(0, 1) < order_prob:           
                                customer.order_dict[m] = 1
                                client.demand = client.demand + 1
                        else:
                            order_prob = min(adjusted_purchase_probs[cu-1] + influ*m,1) 
                                                                               
                                                         
                            if random.uniform(0, 1) < order_prob:           
                                customer.order_dict[m] = 1
                                client.demand = client.demand + 1
                    client.st = client.demand * 0.1            
            
    for m in range(1,len(models)+1):
        dis(models[m])

"距离矩阵计算"
def dis(model):     
    list_temp = list(model.client_dict)
    if len(list_temp) < 200:
        for i0 in range(0,len(list_temp)):
            from_node_id = list_temp[i0]
            if i0 != (len(list_temp)-1):
                for j0 in range(i0 + 1, len(list_temp)):
                    to_node_id = list_temp[j0]
                    distance = math.sqrt((model.client_dict[from_node_id].x_coord - model.client_dict[to_node_id].x_coord) ** 2 + (model.client_dict[from_node_id].y_coord - model.client_dict[to_node_id].y_coord) ** 2)
                    model.distance_matrix[from_node_id, to_node_id] = int(distance)/1000
                    model.distance_matrix[to_node_id, from_node_id] = int(distance)/1000
            for _, depot in model.depot_dict.items():
                distance = math.sqrt((model.client_dict[from_node_id].x_coord - depot.x_coord) ** 2 + (model.client_dict[from_node_id].y_coord - depot.y_coord) ** 2)
                model.distance_matrix[from_node_id, depot.id] = int(distance)/1000
                model.distance_matrix[depot.id, from_node_id] = int(distance)/1000
    else:
        for i0 in range(0,len(list_temp)):
            from_node_id = list_temp[i0]
            if i0 != (len(list_temp)-1):
                for j0 in range(i0 + 1, len(list_temp)):
                    to_node_id = list_temp[j0]
                    distance = math.sqrt((model.client_dict[from_node_id].x_coord - model.client_dict[to_node_id].x_coord) ** 2 + (model.client_dict[from_node_id].y_coord - model.client_dict[to_node_id].y_coord) ** 2)
                    model.distance_matrix[from_node_id, to_node_id] = int(distance)
                    model.distance_matrix[to_node_id, from_node_id] = int(distance)
            for _, depot in model.depot_dict.items():
                distance = math.sqrt((model.client_dict[from_node_id].x_coord - depot.x_coord) ** 2 + (model.client_dict[from_node_id].y_coord - depot.y_coord) ** 2)
                model.distance_matrix[from_node_id, depot.id] = int(distance)
                model.distance_matrix[depot.id, from_node_id] = int(distance)
                    
                    
def build_neighborhoods(model):
    h = model.k
    clients = list(model.client_dict.values())
    for client in clients:
        neighbors_sorted = sorted(
            (c for c in clients if c.id != client.id),
            key=lambda c: model.distance_matrix.get((client.id, c.id), float('inf'))
        )
        client.neighboors = [n.id for n in neighbors_sorted[:h]]

"两节点之间的行驶时间计算"
                                        
                                                                              
                 
                                                              
                                      
                                      
                                                           
                   
                                                                      
                                           
                                                                                
                                          
                                     
                                         
              

def TravelTime(node_1, node_2, model):
    velocity = 15
    t = 0      
    travel_dis = model.distance_matrix[node_1.id, node_2.id]
    t = travel_dis/velocity
    return t

"判断是否满足时间窗约束"
def twIsFeasible(preclient,sub1,sub2, model):                                 
    flag = 1
    for j in range(len(sub1)):
        if j == 0:
            sub1[j].at = preclient.bs + preclient.st + TravelTime(preclient, sub1[j], model)
        else:
            sub1[j].at = sub1[j-1].bs +sub1[j-1].st + TravelTime(sub1[j-1], sub1[j], model)                      
        if sub1[j].at > sub1[j].lt:
            flag = 0
            return flag
        sub1[j].bs = max(sub1[j].et,sub1[j].at)
    if len(sub1) == 0:
        sub1 = copy.deepcopy(preclient)
    if len(sub2) != 0:
        for j in range(len(sub2)):                                 
            if j == 0:
                sub2[j].at = sub1[-1].bs +sub1[-1].st + TravelTime(sub1[-1], sub2[j], model)
            else:
                sub2[j].at = sub2[j-1].bs +sub2[j-1].st + TravelTime(sub2[j-1], sub2[j], model)
            if sub2[j].at > sub2[j].lt:
                flag = 0
                return flag
            sub2[j].bs = max(sub2[j].et,sub2[j].at)
        return flag
    else:                     
        return flag

"计算路径中每个客户的到达时间和开始服务时间"
def calAt(route, model):
    route.way[0].at = 0; route.way[0].bs = 0;
    for i in range(1,len(route.way)):
        route.way[i].at = route.way[i-1].bs + route.way[i-1].st + TravelTime(route.way[i-1], route.way[i], model)
        route.way[i].bs = max(route.way[i].et, route.way[i].at)
    

"对已存在的路径插入客户"
def InsertClient(client, route, i, model):
    route.loading = route.loading - client.demand          
    route.way.insert(i,client)                                                                 
    route = calAt(route, model)
    return route

"时间窗惩罚成本计算"
def Time_Violation(route):
    global M
    hardtw=600; Cwait=0.01; Cdelay=0.02;
    Time_Viocost = 0
    for i in range(1,len(route.way)-1):
        Time_Viocost = Time_Viocost + Cwait * (route.way[i].bs - route.way[i].at)/6                         
        if route.way[i].at > route.way[i].lt and route.way[i].at <= route.way[i].lt+ hardtw:
            Time_Viocost = Time_Viocost + (route.way[i].at - route.way[i].lt) * Cdelay/6
        elif route.way[i].at > route.way[i].lt + hardtw:
            Time_Viocost = Time_Viocost + hardtw*Cdelay/6 + M * (route.way[i].at - route.way[i].lt-hardtw)*2/6
    return Time_Viocost

"碳排放成本计算，与行驶的总距离以及要配送的总量相关"
def Cal_CO2cost(route, model):
    Cemis=0.2; carboncost=0;
    eo=2.61; Por=0.4; Pmax=0.45;                                        
    if len(model.client_dict) > 30:
        for i in range(1,len(route.way)):
            fromtodis=0
            for j in range(i+1):
                if j >0:
                    distance = model.distance_matrix[route.way[j-1].id,route.way[j].id]
                else:
                    distance = 0
                fromtodis = fromtodis + distance
            carboncost = carboncost + (Por + route.way[i].demand/model.vehCapacity*(Pmax - Por))*eo*Cemis*fromtodis
        carboncost += model.distance_matrix[route.way[-2].id,route.way[-1].id]*Por*eo*Cemis
    else:      
                                                    
        total_distance = 0
        for i in range(1, len(route.way)):
            from_id = route.way[i-1].id
            to_id = route.way[i].id
            total_distance += model.distance_matrix[from_id, to_id]
                                                                        
            total_load = sum([node.demand for node in route.way[1:-1]])                                     
            veh_capacity = model.vehCapacity

                                                                    
            load_ratio = total_load / veh_capacity if veh_capacity > 0 else 0
            carboncost = (Por + load_ratio * (Pmax - Por)) * eo * Cemis * total_distance

    return carboncost

"运输成本计算"
def Cal_Transcost(route,model):
    totaldis=0;C1trans = 5 - sum(i.demand for i in route.way)/ model.vehCapacity * 1;                       
    for i in range(len(route.way)-1):
        j = i + 1
        totaldis = totaldis + model.distance_matrix[route.way[i].id,route.way[j].id]
    transcost = C1trans * totaldis * 0.1
                                   
    return transcost

"从消费者获得的运费计算"
def Cal_Delivery(route, model):
    totaldemand = 0; deliver_fee = model.deliver_fee                 
    for i in range(len(route.way)-1):
        j = i + 1
        totaldemand = totaldemand + route.way[j].demand
    deliveryearn = totaldemand * deliver_fee
    return deliveryearn

def Cal_loading_rate(solution, model):
    sum_rate = 0
    for r in solution.route_list:
        rate1 = (model.vehCapacity-r.loading)/model.vehCapacity
        sum_rate += rate1
    load_rate = sum_rate/max(model.regulartruck_num, len(solution.route_list))
    solution.loading_rate = load_rate
    return load_rate
       
"目标函数值计算"
def Multi_Obj(solution, model):
    global vehcost1          
    regulartruck_num = model.regulartruck_num
    if len(model.client_dict)<30:
        vehcost1 = 100
    else:
        vehcost1 = 1000
    add_truck = vehcost1 * model.ratio
    fixcost = regulartruck_num * vehcost1
                                                                         
    cost_obj = fixcost
    if len(solution.route_list) > regulartruck_num:
        addtional_cost = add_truck * (len(solution.route_list) - regulartruck_num)
        cost_obj = cost_obj + addtional_cost
    else:
        addtional_cost = 0
  
    Time_Viocost = 0
    CO2cost = 0
    transcost = 0
    deliveryearn = 0
    
    for r in range(len(solution.route_list)):
        Time_Viocost = Time_Viocost + Time_Violation(solution.route_list[r])
        CO2cost = CO2cost + Cal_CO2cost(solution.route_list[r], model)
        transcost = transcost + Cal_Transcost(solution.route_list[r], model)
                                                                                   
        deliveryearn = 0
    cost_obj =cost_obj + Time_Viocost + CO2cost + transcost - deliveryearn 
    solution.cost_obj = cost_obj
    solution.cost_items = [cost_obj, transcost, CO2cost, Time_Viocost, deliveryearn, fixcost, addtional_cost]
                                
    return cost_obj/3

def Cal_Workobj(solution, model):
    vehCapacity = model.vehCapacity
    a = 4; b = 1.5;                                       
                           
    workload_list = []
          
    dists = []
    loads = []
    for r in solution.route_list:
        totaldis = 0.0
        for i in range(len(r.way) - 1):
            totaldis += model.distance_matrix[r.way[i].id, r.way[i+1].id]
        dists.append(totaldis)
        loads.append(vehCapacity - r.loading)

    dists = np.array(dists, dtype=float)
    loads = np.array(loads, dtype=float)

                        
    util = loads / (vehCapacity + 1e-9)

                         
    if len(dists) > 1:
        q1, q3 = np.percentile(dists, [25, 75])
        scale = max(1e-9, q3 - q1)
        dist_norm = np.clip((dists - q1) / scale, 0.0, 1.0)
    else:
        dist_norm = np.zeros_like(dists)

                                          
    workload = a * util + b * (dist_norm)           
    workload_list = workload.tolist()
    Max_load = max(workload_list)
    Min_load = min(workload_list)
    
                       
                              
                            
                                       
                              
    if len(model.client_dict) < 30:
              
        workload_obj = Max_load-Min_load
    else:
             
        workload_obj = Max_load/Min_load
        solution.workload_obj = workload_obj
        solution.workload_list = workload_list
    return workload_obj, workload_list 

def GenerateInitialSolution(model):
    vehCapacity = model.vehCapacity
    x_list = list(model.client_dict)
    random.shuffle(x_list)
    route_list = []
    client_dict = copy.deepcopy(model.client_dict)
    route = Route()
    route.loading = vehCapacity
    num = 0
    for i in range(len(x_list)):
        if route.loading == vehCapacity:
            route.route_id = num + 1
        route.loading = route.loading - client_dict[x_list[i]].demand
        if route.loading >= 0:
            route.way.append(client_dict[x_list[i]])
        else:
                                                                        
            sorted_way = sorted(route.way, key=lambda x: x.lt)
            route.way = sorted_way
            start_dep_id = nearest_depot_id(model, route.way[0].id)
            route.way.insert(0, model.depot_dict[start_dep_id])

                            
            end_dep_id = nearest_depot_id(model, route.way[-1].id)
                                                       
            route.way.append(model.depot_dict[end_dep_id])
            route_list.append(route)
            num = num + 1
            route = Route()
            route.loading = vehCapacity
            route.route_id = num + 1
            route.way.append(client_dict[x_list[i]])
            route.loading = route.loading - client_dict[x_list[i]].demand
        if i == len(x_list)-1:
                                                                        
            sorted_way = sorted(route.way, key=lambda x: x.lt)
            route.way = sorted_way
            start_dep_id = nearest_depot_id(model, route.way[0].id)
            route.way.insert(0, model.depot_dict[start_dep_id])

                            
            end_dep_id = nearest_depot_id(model, route.way[-1].id)
                                                       
            route.way.append(model.depot_dict[end_dep_id])
           
            route_list.append(route)                           
    s = Sol()
    s.route_list = route_list
    for i in s.route_list:
        calAt(i, model)
    return s

"创造文件相关函数"
def clearFile(filePath, fileName):
    f = open(f"{filePath}{fileName}", 'w')
    f.close()

def writeFile(filePath, text, _filePath="models.txt"):
    f = open(filePath + _filePath, "a")
    f.write(text)

"VNS产生新解"
def vIsFeasible(route, sub_remove, sub_add):
            
    m = route.loading
    
                      
    freed = sum(node.demand for node in sub_remove)
                     
    needed = sum(node.demand for node in sub_add)
    
                              
    m = m + freed - needed
    
    return 1 if m >= 0 else 0

def changedepot(i, route, model):
    if len(route.way) < 2:
        return         

                
    if i == 1:
                   
        cust_id = route.way[1].id
        start_dep_id = nearest_depot_id(model, cust_id)
        route.way[0] = model.depot_dict[start_dep_id]

                                        
    else:
        if len(route.way) >= 2:
            cust_id = route.way[-2].id
            end_dep_id = nearest_depot_id(model, cust_id)
            route.way[-1] = model.depot_dict[end_dep_id]
        
def calV(route,model):
    vehCapacity = model.vehCapacity
    route.loading = vehCapacity
    for i in range(len(route.way)):
        route.loading = route.loading - route.way[i].demand
    
def cross_exchange(r1, r2, solution, nsubmax, model):
    Picross = 0.1
    flag = 1
    
          
    route1 = solution.route_list[r1]
    route2 = solution.route_list[r2]

                     
    le1 = len(route1.way) - 2
    le2 = len(route2.way) - 2
    
                  
    if le1 <= 0 or le2 <= 0:
        return 0
    
                         
    max_sub1 = min(nsubmax, le1)
    max_sub2 = min(nsubmax, le2)
    if max_sub1 <= 0 or max_sub2 <= 0:
        return 0
    
                       
    nsub1 = random.randint(1, max_sub1)
    nsub2 = random.randint(1, max_sub2)
    
                                   
    max_start1 = le1 - nsub1 + 1                        
    max_start2 = le2 - nsub2 + 1
    if max_start1 <= 0 or max_start2 <= 0:
        return 0
    
    i1 = random.randint(1, max_start1)                  
    i2 = random.randint(1, max_start2)                  
    
                         
    sub1 = route1.way[i1 : i1 + nsub1]
    sub2 = route2.way[i2 : i2 + nsub2]
    
                       
    if random.random() < Picross:
        sub1 = list(reversed(sub1))
    if random.random() < Picross:
        sub2 = list(reversed(sub2))
    
                       
                             
    if vIsFeasible(route1, sub1, sub2) != 1:
        return 0
                             
    if vIsFeasible(route2, sub2, sub1) != 1:
        return 0
    
                                                          
    newroute1 = Route()
    newroute2 = Route()
    newroute1.way = route1.way[:i1] + sub2 + route1.way[i1 + nsub1 :]
    newroute2.way = route2.way[:i2] + sub1 + route2.way[i2 + nsub2 :]
    
                      
    solution.route_list[r1] = newroute1
    solution.route_list[r2] = newroute2
    
                               
                                              
    if i1 == 1 or (i1 + nsub1) == len(newroute1.way) - 2:
        changedepot(i1, newroute1, model)
    if i2 == 1 or (i2 + nsub2) == len(newroute2.way) - 2:
        changedepot(i2, newroute2, model)
    
                       
    calAt(newroute1, model)
    calAt(newroute2, model)
    calV(newroute1, model)
    calV(newroute2, model)
    
    return flag

def sub_Generate(flag, up_list, down_list, New_solution, nsubmax, model):
    workload_1 = 0; workload_2 = 0;
    route_list = []
    workload_1 = random.choice(up_list)
    workload_2 = random.choice(down_list)
    if workload_1 == workload_2:
        return flag, route_list
    r1 = New_solution.workload_list.index(workload_1)
    r2 = New_solution.workload_list.index(workload_2)                
    flag = cross_exchange(r1, r2, New_solution, nsubmax, model)
    route_list.append(r1)
    route_list.append(r2)
    return flag, route_list

def GenerteNewSolution(solution, k, model):
    flag = 0; nsubmax = k;
    retry = 0
    workload_list = solution.workload_list.copy()
    if len(workload_list) < 3:
        return solution
    New_solution = copy.deepcopy(solution)
    workload_list.sort()
    le = len(workload_list)
    up_list = workload_list[: int(le/2)]
    down_list = workload_list[int(le/2) :]
    max_retry = 1                  
    while flag == 0 and retry < max_retry:
        try:
            flag, route_list = sub_Generate(flag, up_list, down_list, New_solution, nsubmax, model)
        except Exception as e: 
            retry += 1
            continue
    
    if flag == 0:
        return solution
          
    r1 = route_list[0]
    r2 = route_list[1]
    route1 = New_solution.route_list[r1]
    route2 = New_solution.route_list[r2]
    if len(route1.way) == 2:
        New_solution.route_list.remove(route1)
    if len(route2.way) == 2:
        New_solution.route_list.remove(route2)
    return New_solution

                                                                                      
def _get_dm_accessor(model):
    get = model.distance_matrix.get
    return lambda i, j: get((i, j), 0.0)

def _delta_relocate_edges(dm, way_i, p, way_j, q):
                                     
    x = way_i[p]; x_id = x.id
    a = way_i[p-1].id
    b = way_i[p+1].id
    delta_remove_i = dm(a, b) - dm(a, x_id) - dm(x_id, b)

    u = way_j[q-1].id
    v = way_j[q].id
    delta_insert_j = dm(u, x_id) + dm(x_id, v) - dm(u, v)
    return delta_remove_i + delta_insert_j

def _apply_relocate_in_place(solution, model, ri, p, rj, q):
    R = solution.route_list[ri]
    S = solution.route_list[rj]
    x = R.way.pop(p)
    R.loading += x.demand
    S.way.insert(q, x)
    S.loading -= x.demand
    calAt(R, model); calAt(S, model)
    solution.cost_obj = Multi_Obj(solution, model)

def _delta_exchange_edges(dm, way_i, p, way_j, q):
    xi = way_i[p]; yi = way_i[p-1]; zi = way_i[p+1]
    xj = way_j[q]; yj = way_j[q-1]; zj = way_j[q+1]
    return (dm(yi.id, xj.id) + dm(xj.id, zi.id) - dm(yi.id, xi.id) - dm(xi.id, zi.id) +
            dm(yj.id, xi.id) + dm(xi.id, zj.id) - dm(yj.id, xj.id) - dm(xj.id, zj.id))

def _apply_exchange_in_place(solution, model, ri, p, rj, q):
    R = solution.route_list[ri]; S = solution.route_list[rj]
    xi = R.way[p]; xj = S.way[q]
    R.loading += xi.demand - xj.demand
    S.loading += xj.demand - xi.demand
    R.way[p], S.way[q] = xj, xi
    calAt(R, model); calAt(S, model)
    solution.cost_obj = Multi_Obj(solution, model)

def _delta_two_opt_star_edges(dm, way_i, p, way_j, q):
                                                                           
    return (dm(way_i[p-1].id, way_j[q].id) + dm(way_j[q-1].id, way_i[p].id)
           -dm(way_i[p-1].id, way_i[p].id) - dm(way_j[q-1].id, way_j[q].id))

def _apply_two_opt_star_in_place(solution, model, ri, p, rj, q):
    R = solution.route_list[ri]; S = solution.route_list[rj]
    tail_i = R.way[p:-1]              
    tail_j = S.way[q:-1]
    dem_i = sum(n.demand for n in tail_i)
    dem_j = sum(n.demand for n in tail_j)
    R.loading += dem_i - dem_j
    S.loading += dem_j - dem_i
    R.way = R.way[:p] + tail_j + [R.way[-1]]
    S.way = S.way[:q] + tail_i + [S.way[-1]]
    calAt(R, model); calAt(S, model)
    solution.cost_obj = Multi_Obj(solution, model)

def _delta_two_opt_intra_edges(dm, way, i, j):
                                               
    a = way[i-1].id; b = way[i].id; c = way[j].id; d = way[j+1].id
    return (dm(a, c) + dm(b, d)) - (dm(a, b) + dm(c, d))

def _apply_two_opt_intra_in_place(solution, model, r_idx, i, j):
    R = solution.route_list[r_idx]
    R.way[i:j+1] = reversed(R.way[i:j+1])
    calAt(R, model)
    solution.cost_obj = Multi_Obj(solution, model)

def _try_relocate(solution, model):
    dm = _get_dm_accessor(model)
    routes = solution.route_list

    for i, route_i in enumerate(routes):
        way_i = route_i.way
        if len(way_i) <= 3:
            continue
        for pos in range(1, len(way_i)-1):
            client = way_i[pos]
            N = set(getattr(client, "neighboors", []))        

            for j, route_j in enumerate(routes):
                if i == j: 
                    continue
                if route_j.loading < client.demand:                
                    continue

                way_j = route_j.way
                                         
                for q in range(1, len(way_j)):
                    u = way_j[q-1].id; v = way_j[q].id
                    if N and (u not in N) and (v not in N):
                        continue

                    delta = _delta_relocate_edges(dm, way_i, pos, way_j, q)
                    if delta < -1e-12:
                        _apply_relocate_in_place(solution, model, i, pos, j, q)
                        return solution
    return solution

def _try_exchange(solution, model):
    dm = _get_dm_accessor(model)
    routes = solution.route_list

    for i, route_i in enumerate(routes):
        way_i = route_i.way
        if len(way_i) <= 3:
            continue
        for j in range(i+1, len(routes)):
            route_j = routes[j]
            way_j = route_j.way
            if len(way_j) <= 3:
                continue

            for pos_i in range(1, len(way_i)-1):
                ci = way_i[pos_i]
                N = set(getattr(ci, "neighboors", []))          

                for pos_j in range(1, len(way_j)-1):
                    cj = way_j[pos_j]
                    if N and (cj.id not in N):
                        continue

                    load_i_new = route_i.loading + ci.demand - cj.demand
                    load_j_new = route_j.loading + cj.demand - ci.demand
                    if load_i_new < 0 or load_j_new < 0:
                        continue

                    delta = _delta_exchange_edges(dm, way_i, pos_i, way_j, pos_j)
                    if delta < -1e-12:
                        _apply_exchange_in_place(solution, model, i, pos_i, j, pos_j)
                        return solution
    return solution

def _try_2opt_star(solution, model):
    dm = _get_dm_accessor(model)
    routes = solution.route_list

    for i in range(len(routes)):
        route_i = routes[i]; way_i = route_i.way
        if len(way_i) <= 3:
            continue
        for j in range(i+1, len(routes)):
            route_j = routes[j]; way_j = route_j.way
            if len(way_j) <= 3:
                continue

            for pos_i in range(1, len(way_i)-1):
                node_i = way_i[pos_i]
                N = set(getattr(node_i, "neighboors", []))

                for pos_j in range(1, len(way_j)-1):
                                      
                    if N and (way_j[pos_j].id not in N) and (way_j[pos_j-1].id not in N):
                        continue

                    delta = _delta_two_opt_star_edges(dm, way_i, pos_i, way_j, pos_j)
                    if delta < -1e-12:
                                         
                        dem_i = sum(n.demand for n in way_i[pos_i:-1])
                        dem_j = sum(n.demand for n in way_j[pos_j:-1])
                        if route_i.loading + dem_i - dem_j < 0: 
                            continue
                        if route_j.loading + dem_j - dem_i < 0:
                            continue

                        _apply_two_opt_star_in_place(solution, model, i, pos_i, j, pos_j)
                        return solution
    return solution

def _try_2opt_routes(solution, model):
    dm = _get_dm_accessor(model)
    routes = solution.route_list

    for r_idx, route in enumerate(routes):
        way = route.way
        if len(way) <= 4:
            continue
        for i in range(1, len(way)-2):
            for j in range(i+1, len(way)-1):
                delta = _delta_two_opt_intra_edges(dm, way, i, j)
                if delta < -1e-12:
                    _apply_two_opt_intra_in_place(solution, model, r_idx, i, j)
                    return solution
    return solution

def hgs_local_search(solution, model, max_tries=1):
    improved_solution = copy.deepcopy(solution)
    best_cost = improved_solution.cost_obj

    operators = [_try_relocate, _try_exchange, _try_2opt_star, _try_2opt_routes]
                                         
    ops_order = operators.copy()
    random.shuffle(ops_order)        
    for op in ops_order:
        new_solution = op(improved_solution, model)
        if new_solution.cost_obj < best_cost:
            improved_solution = new_solution
            best_cost = new_solution.cost_obj
            break           

    return improved_solution

                                                                                    

"Pareto比较"

def isSolutionDominateArchive(s, archive):
    for a in archive:
        if isDominate(s, a):                                            
            return True 
    
def isArchiveDominateSolution(archive, s):
    for a in archive:
        if isDominate(a, s):                                      
            return True   
        
                                        
def getDominatedCount(s, archive):
    s.dominationCount = 0
    for solution in archive:
        if isDominate(solution, s):
            s.dominationCount = s.dominationCount + 1 
        return s.dominationCount
        
def calculateDeltaF(s, s_prime, archive):
    F_S = getDominatedCount(s, archive) + 1
    F_S_prime = getDominatedCount(s_prime, archive) + 1
    return (1 / (len(archive) + 2)) * (F_S_prime - F_S)
        

def calcArchiveDomination(archive):
                                         
    for a in archive:
        a.dominationCount = 0        
    for i, _ in enumerate(archive):
        for j, _ in enumerate(archive):
            if isDominate(archive[i], archive[j]):
                                                                                                                                                                                       
                archive[j].dominationCount = archive[j].dominationCount + 1        
    return archive
    
def updateArchive(s, archive):
                  
    archive.append(s)
    archive = calcArchiveDomination(archive)
    tempArchive = []
    for a in archive:
        if a.dominationCount < 1:
            tempArchive.append(a) 
    return tempArchive
    
                         
def isDominate(s, s_prime):
    if s.cost_obj <= s_prime.cost_obj:
        if s.workload_obj <= s_prime.workload_obj:
            if s.cost_obj < s_prime.cost_obj or s_prime.workload_obj < s_prime.workload_obj:
                return True

def printArchive(archive):
    for a in archive:
        print("Model:" + str(a.cost_obj) + "-" + str(a.workload_obj) + "-" + str(a.dominationCount))
        print("*" * 50)

def rndProb():
    return random.random()
    
                                      
def accProb(s, s_prime, archive, temperature):
    deltaF = calculateDeltaF(s, s_prime, archive)
    return math.exp(-deltaF / temperature)

def savelist(_list, name):
    pickle_out = open(f"Results/{name}.pickle","wb")
    pickle.dump(_list, pickle_out)
    pickle_out.close()

"选取帕累托解集综合表现好的solution"
                  
def Policy_1(archive):
    cost = {}
    workload = {}
    top_archive = []
    rank = 100000
    select_id = 0
    for i in range(len(archive)):
        cost[i] = archive[i].cost_obj
        workload[i] = archive[i].workload_obj
    cost_order = sorted(cost.items(), key = lambda x:x[1], reverse = False)
    workload_order = sorted(workload.items(), key = lambda x:x[1], reverse = False)
    for j in range(int(len(cost_order)/2)):
        i = cost_order[j][0]             
        w = workload[i]
        if (i,w) in workload_order[:int(len(workload_order)/2)]:
            top_archive.append(archive[i])
        if rank > j + workload_order.index((i,w)):
            select_id = i
            rank = j + workload_order.index((i,w))
    return select_id, top_archive

                  
def Policy_2(archive):
    cost = {}
    workload = {}
    top_archive = []
    rank = 100000
    select_id = 0
    for i in range(len(archive)):
        cost[i] = archive[i].cost_obj
        workload[i] = archive[i].workload_obj
    cost_order = sorted(cost.items(), key = lambda x:x[1], reverse = False)
    workload_order = sorted(workload.items(), key = lambda x:x[1], reverse = False)
    for j in range(int(len(cost_order)/2)):
        i = cost_order[j][0]             
        w = workload[i]
        if (i,w) in workload_order[:int(len(workload_order)/2)]:
            top_archive.append(archive[i])
        if rank > max(j, workload_order.index((i,w))):
            select_id = i
            rank = max(j, workload_order.index((i,w)))
    return select_id, top_archive
                             
def Policy_3(archive):
    cost = {}
    workload = {}
    top_archive = []
                                                 
    for i in range(len(archive)):
        cost[i] = archive[i].cost_obj
        workload[i] = archive[i].workload_obj
                               
    cost_order = sorted(cost.items(), key=lambda x: x[1], reverse=False)
    workload_order = sorted(workload.items(), key=lambda x: x[1], reverse=False)
    
                                                                          
    select_id = cost_order[0][0]

                                                                                     
    for j in range(int(len(cost_order) / 2)):
        i = cost_order[j][0]                  
        w = workload[i]
        if (i, w) in workload_order[:int(len(workload_order) / 2)]:
            top_archive.append(archive[i])
    
    return select_id, top_archive

def nearest_depot_id(model, client_id):
    best_dep = None
    best_dist = math.inf
    dm = model.distance_matrix

    for dep_id in model.depot_dict.keys():                      
                                                      
                             
        try:
            d = dm[(dep_id, client_id)]
        except KeyError:
                                           
            d = dm[dep_id, client_id]
        if d < best_dist:
            best_dist = d
            best_dep = dep_id

    if best_dep is None:
        raise ValueError("找不到任意车场到客户的距离，请检查 distance_matrix / depot_dict。")
    return best_dep


class Individual():
    def __init__(self,x,model):
        vehCapacity = model.vehCapacity
        self.x = x
        self.nnd = 0
        self.route_list = []
        self.paretorank = 0
        client_dict = copy.deepcopy(model.client_dict)
        route = Route()
        route.loading = vehCapacity
        num = 0
        for i in range(len(x)):
            if route.loading == vehCapacity and len(route.way) < 2:
                route.route_id = num + 1
            loading = route.loading - client_dict[x[i]].demand
            if loading >= 0:
                route.way.append(client_dict[x[i]])
                route.loading = loading
            else:
                                                                            
                sorted_way = sorted(route.way, key=lambda x: x.lt)
                route.way = sorted_way
                start_dep_id = nearest_depot_id(model, route.way[0].id)
                route.way.insert(0, model.depot_dict[start_dep_id])

                                
                end_dep_id = nearest_depot_id(model, route.way[-1].id)
                                                           
                route.way.append(model.depot_dict[end_dep_id])
                
                self.route_list.append(route)
                num = num + 1
                route = Route()
                route.loading = vehCapacity
                route.route_id = num + 1
                route.way.append(client_dict[x[i]])
                route.loading = route.loading - client_dict[x[i]].demand
            if i == len(x)-1:
                                                                            
                sorted_way = sorted(route.way, key=lambda x: x.lt)
                route.way = sorted_way
                start_dep_id = nearest_depot_id(model, route.way[0].id)
                route.way.insert(0, model.depot_dict[start_dep_id])

                                
                end_dep_id = nearest_depot_id(model, route.way[-1].id)
                                                           
                route.way.append(model.depot_dict[end_dep_id])
               
                self.route_list.append(route)
                
                
        s = Sol()
        s.route_list = self.route_list
        s.model = model
        
        x_update=[]
        for i in s.route_list:
            calAt(i, model)
            for j in i.way[1:-1]:
                x_update.append(j.id)
        f1 = Multi_Obj(s, model)
        f2, s.workload_list = Cal_Workobj(s, model)
        self.f=[f1,f2]
        self.x = x_update      

def initial(N, model, x_num, x_list, f_num):
    P=[]
                   
    for i in range(N):
        chromo = x_list
        random.shuffle(chromo)
        P.append(Individual(chromo,model))
    return P

def is_x_already_in_chromo(x_value, chromo_list):
    for member in chromo_list:
        if member.x == x_value:
            return True
    return False


def SAVNS(off_x,model, T_init = 0.577078016, T_final = 0.12, cr = 0.85, nbr_total_iter = 25):
                             
              
    if len(off_x.route_list) == 1:
        flag = 0
        off_xlist = [off_x]
        return flag, off_xlist
        
    start_time = time.time()
    run_time = 0
    modelNo = 0          
    nbr_outer_iter = int(math.log(T_final / T_init) / math.log(cr))
    nbr_inner_iter = int(nbr_total_iter / nbr_outer_iter)
    s = Sol()            
    s.route_list = off_x.route_list
    s.model = model                                                     
    s.cost_obj = off_x.f[0]
    s.workload_obj = off_x.f[1]
    s_prime = None                  
    s_best = s            
    archive = []       
    results = []           
    archive.append(s)
    cost_obj = Multi_Obj(s, model)
    workload_obj, workload_list = Cal_Workobj(s, model)
    results.append({'cost_obj': cost_obj,'workload_obj': workload_obj, 'workload_list': workload_list})
    kmax = 6
    local_p = 0.0
    T_current = T_init
    inner_counter = 0
    outer_counter = 0
    archiveList = []
    while outer_counter < nbr_outer_iter or modelNo < nbr_total_iter:
        inner_counter = 0
        k = 3
        if len(model.client_dict) < 10:
            k = 1
        for inner_counter in range(0,nbr_inner_iter):
            if k>1:
                k += 1
            modelNo = modelNo + 1
            if modelNo > nbr_total_iter:
                break
                                                   
            if random.random() < local_p:
                s_prime = hgs_local_search(s, model)
                s_prime = GenerteNewSolution(s_prime,k,model)
            else:
                s_prime = GenerteNewSolution(s,k,model)
            temcost_obj = Multi_Obj(s_prime, model)
            temworkload_obj, workload_list = Cal_Workobj(s_prime, model)
                                                                               
            acceptModel = False
            if isDominate(s, s_prime):
                p_acc = accProb(s, s_prime, archive, T_current)
                if rndProb() < p_acc:
                    s = s_prime
                    acceptModel = True
            else:
                if isSolutionDominateArchive(s_prime, archive):                                            
                    s = s_prime
                    archive = updateArchive(s_prime, archive)
                    acceptModel = True
                elif isArchiveDominateSolution(archive, s_prime):                                       
                    a_star = random.choice(archive)
                    rnd01 = rndProb()
                    if isDominate(s_prime, s):                 
                        p_acc = accProb(a_star, s_prime, archive, T_current)
                        if rnd01 < p_acc:
                            s = s_prime
                            acceptModel = True
                        else:
                            s = a_star
                            acceptModel = True
                    elif isDominate(s, s_prime) == False:                         
                        p_acc = accProb(s, s_prime, archive, T_current)
                        if rnd01 < p_acc:
                            p_acc = accProb(a_star, s_prime, archive, T_current)
                            if rnd01 < p_acc:
                                s = s_prime
                                acceptModel = True
                            else:
                                s = a_star
                                acceptModel = True
                        else:
                            p_acc = accProb(a_star, s, archive, T_current)
                            if rnd01 >= p_acc:
                                s = a_star
                                acceptModel = True             
                else:                                                                
                    s = s_prime
                    archive = updateArchive(s_prime, archive)
                    acceptModel = True
                    
            if acceptModel:
                archiveList.append((s, s.cost_obj, s.workload_obj))
            results.append({'cost_obj': s_prime.cost_obj,'workload_obj': s_prime.workload_obj, 'workload_list': s_prime.workload_list})      
            inner_counter = inner_counter + 1
            if k == kmax:
                k=3
        if getDominatedCount(s_best, archive) == 0:
                                                        
                                 
            select_id, top_archive = Policy_3(archive)
            s_best = archive[select_id]      
            if len(top_archive) > 0 and random.random() > 0.5:
                archive = top_archive               
            s = s_best
        else:
            s_best = random.choice(archive)
        if outer_counter < nbr_outer_iter:
            T_current = T_current * cr
            outer_counter = outer_counter + 1
            run_time = time.time() - start_time
    off_xlist = []
    for a in archive:
        off_x1 = copy.deepcopy(off_x)
        off_x1.x = []
        off_x1.nnd = 0
        for route in a.route_list:
            for w in route.way[1:-1]:
                off_x1.x.append(w.id)
        off_x1.f = [a.cost_obj,a.workload_obj]
        off_x1.route_list = a.route_list
        off_xlist.append(off_x1)
    flag = 0
   
    return flag, off_xlist


def non_domination_sort(N,chromo,f_num,x_num):
                                         
                  
    pareto_rank=1
    F={}        
    F[pareto_rank]=[]                        
    pn={}
    ps={}
    for i in range(N):
                                       
        pn[i]=0         
        ps[i]=[]        
        for j in range(N):
            less=0                     
            equal=0                     
            greater=0                     
            for k in range(f_num):
                if (chromo[i].f[k]<chromo[j].f[k]):
                    less=less+1
                elif (chromo[i].f[k]==chromo[j].f[k]):
                    equal=equal+1
                else:
                    greater=greater+1
            if (less==0 and equal!=f_num):
                pn[i]=pn[i]+1
            elif (greater==0 and equal!=f_num):
                ps[i].append(j)
        if (pn[i]==0):
            chromo[i].paretorank=1          
            F[pareto_rank].append(i)
                               
    while (len(F[pareto_rank])!=0):
        temp=[]
        for i in range(len(F[pareto_rank])):
            if (len(ps[F[pareto_rank][i]])!=0):
                for j in range(len(ps[F[pareto_rank][i]])):
                    pn[ps[F[pareto_rank][i]][j]]=pn[ps[F[pareto_rank][i]][j]]-1        
                    if pn[ps[F[pareto_rank][i]][j]]==0:
                        chromo[ps[F[pareto_rank][i]][j]].paretorank=pareto_rank+1          
                        temp.append(ps[F[pareto_rank][i]][j])
        pareto_rank=pareto_rank+1
        F[pareto_rank]=temp
    return F,chromo

def crowding_distance_sort(F,chromo_non,f_num,x_num):
          
    ppp=[]
                          
    temp=sorted(chromo_non,key=lambda Individual:Individual.paretorank)                
    index1=[]
    for i in range(len(temp)):
        index1.append(chromo_non.index(temp[i]))   
                     
    current_index = 0
    for pareto_rank in range(len(F)-1):                                    
        nd=np.zeros(len(F[pareto_rank+1]))         
        y=[]             
        yF=np.zeros((len(F[pareto_rank+1]),f_num))
        for i in range(len(F[pareto_rank+1])):
            y.append(temp[current_index + i])
        current_index=current_index + i + 1
                    
        for i in range(f_num):
                                
            index_objective=[]               
            objective_sort=sorted(y,key=lambda Individual:Individual.f[i])             
            for j in range(len(objective_sort)):
                index_objective.append(y.index(objective_sort[j]))
                               
            fmin=objective_sort[0].f[i]
            fmax=objective_sort[len(objective_sort)-1].f[i]
                                    
            yF[index_objective[0]][i]=float("inf")
            yF[index_objective[len(index_objective)-1]][i]=float("inf")
                                                  
            j=1
            while (j<=(len(index_objective)-2)):
                pre_f=objective_sort[j-1].f[i]
                next_f=objective_sort[j+1].f[i]
                if (fmax-fmin==0):
                    yF[index_objective[j]][i]=float("inf")
                else:
                    yF[index_objective[j]][i]=float((next_f-pre_f)/(fmax-fmin))
                j=j+1
                    
        nd=np.sum(yF,axis=1)
        for i in range(len(y)):
            y[i].nnd=nd[i]
            ppp.append(y[i])
    return ppp

def tournament_selection2(chromo,N):
    touranment=2
    a=round(N/2)
    chromo_candidate=np.zeros(touranment)
    chromo_rank=np.zeros(touranment)
    chromo_distance=np.zeros(touranment)
    chromo_parent=[]
    high_rank = []
    for i in range(a):
        flag = 1
        while flag == 1:
            for j in range(touranment):
                chromo_candidate[j]=round(N*random.random())
                if chromo_candidate[j]==N:       
                    chromo_candidate[j]=N-1
            while (chromo_candidate[0] == chromo_candidate[1]):
                chromo_candidate[0]=round(N*random.random())
                if chromo_candidate[0]==N:
                    chromo_candidate[0]=N-1
            for m in range(touranment):
                if chromo_candidate[m] in high_rank:
                    flag = 1
                    continue
                flag = 0
        chromo_rank[0]=chromo[int(chromo_candidate[0])].paretorank
        chromo_rank[1]=chromo[int(chromo_candidate[1])].paretorank
        chromo_distance[0]=chromo[int(chromo_candidate[0])].nnd
        chromo_distance[1]=chromo[int(chromo_candidate[1])].nnd
                   
        minchromo_candidate=np.argmin(chromo_rank)
                   
        if (chromo_rank[0]==chromo_rank[1]):
            maxchromo_candidate=np.argmax(chromo_distance)
            add = int(chromo_candidate[maxchromo_candidate])
            chromo_parent.append(chromo[add])
        else:
            add =  int(chromo_candidate[minchromo_candidate])
            chromo_parent.append(chromo[add])
        high_rank.append(add)
    return chromo_parent

def cross_mutation(chromo_parent,f_num,x_num,pc,pm,yita1,yita2, model):
                  
             
    chromo_offspring=[]
               
    for i in range(round(len(chromo_parent)/2)):
        parent_1=round(len(chromo_parent)*random.random())
        if (parent_1==len(chromo_parent)):
            parent_1=len(chromo_parent)-1
        parent_2=round(len(chromo_parent)*random.random())
        if (parent_2==len(chromo_parent)):
            parent_2=len(chromo_parent)-1
        while (parent_1==parent_2):
            parent_1=round(len(chromo_parent)*random.random())
            if (parent_1==len(chromo_parent)):
                parent_1=len(chromo_parent)-1
        parent1=chromo_parent[parent_1]
        parent2=chromo_parent[parent_2]
        off1=parent1
        off2=parent2
        if(random.random()<pc):
                    
            off1x= copy.deepcopy(parent1.x)
            off2x = copy.deepcopy(parent2.x)
                    
            for j in range(x_num):
                piece_len=random.randint (1, int(x_num/2))             
                u1 = min(random.randint(0,x_num-1),x_num-piece_len)
                u2 = min(random.randint(0,x_num-1),x_num-piece_len)                  
                sub_off1x = off1x[u1:u1+piece_len]
                sub_off2x = off2x[u2:u2+piece_len]
                        
                for m in sub_off2x:
                    off1x.remove(m)
                num = random.randint(0,len(off1x)-1)
                off1x = off1x[:num]+sub_off2x+off1x[num:]
                for m in sub_off1x:
                    off2x.remove(m)
                num = random.randint(0,len(off2x)-1)
                off2x = off2x[:num]+sub_off1x+off2x[num:]
            off1=Individual(off1x,model)
            off2=Individual(off2x,model)
              
        if (random.random()<pm):
            off1x=copy.deepcopy(off1.x)
            off2x=copy.deepcopy(off2.x)
            for j in range(x_num):
                u2=random.random()
                if (u2<0.5):
                    delta=float((2*u2)**(1/(yita2+1))-1)
                else:
                    delta=float(1-(2*(1-u2))**(1/(yita2+1)))
                off11=max(0,min(int(j+delta),len(off1x)))
                off22=max(0,min(int(j+delta),len(off1x)))
                x_off11 = off1x[off11]
                x_off22 = off2x[off22]
                off1x.remove(x_off11)
                off2x.remove(x_off22)
                inser1 = random.randint(0,len(off1x)-1)
                inser2 = random.randint(0,len(off2x)-1)
                off1x.insert(inser1,x_off11)
                off2x.insert(inser2,x_off22)
            off1=Individual(off1x,model)
            off2=Individual(off2x,model)
        chromo_offspring.append(off1)
        chromo_offspring.append(off2)
    return chromo_offspring

def elitism(N,combine_chromo2,f_num,x_num):
    chromo=[]
    index1=0
    index2=0
                       
    chromo_rank=sorted(combine_chromo2,key=lambda Individual:Individual.paretorank)
    flag=chromo_rank[N-1].paretorank
    for i in range(len(chromo_rank)):
        if (chromo_rank[i].paretorank==(flag)):
            index1=i
            break
        else:
            chromo.append(chromo_rank[i])
    for i in range(len(chromo_rank)):
        if (chromo_rank[i].paretorank==(flag+1)):
            index2=i
            break
    temp=[]
    aaa=index1
    if (index2==0):
        index2=len(chromo_rank)
    while (aaa<index2):
        temp.append(chromo_rank[aaa])
        aaa=aaa+1
    temp_crowd=sorted(temp,key=lambda Individual:Individual.paretorank,reverse=True)
    remainN=N-index1
    for i in range(remainN):
        chromo.append(temp_crowd[i])
    return chromo
        
'''
    
    max_rank=chromo_rank[len(chromo_rank)-1].paretorank
    
    prev_index=-1
    for i in range(max_rank):
        
        for j in range(len(chromo_rank)):
            if (chromo_rank[j].paretorank==(i+2)):
                current_index=j-1
                break
        
        if (current_index>(N-1)):
            
            temp=[]
            remain_N=N-prev_index-1
            
            aaa=prev_index+1
            while (aaa<=current_index):
                temp.append(chromo_rank[aaa])
                aaa=aaa+1
            
            tempp=sorted(temp,key=lambda Individual:Individual.paretorank,reverse=True)
            
            for j in range(remain_N):
                chromo.append(tempp[j])
            return chromo
        elif (current_index<(N-1)):
            
            aaa=prev_index+1
            while (aaa<=current_index):
                chromo.append(chromo_rank[aaa])
                aaa=aaa+1
        else:
            
            aaa=prev_index+1
            while (aaa<=current_index):
                chromo.append(chromo_rank[aaa])
                aaa=aaa+1
            return chromo
        prev_index = current_index
'''
        
def Dominate(y1,y2):
    less=0                       
    equal=0                       
    greater=0                       
    for i in range(len(y1)):
        if y1[i]>y2.f[i]:
            greater=greater+1
        elif y1[i]==y2.f[i]:
            equal=equal+1
        else:
            less=less+1
    if(greater==0 and equal!=len(y1)):
        return True           
    elif(less==0 and equal!=len(y1)):
        return False              
    else:
        return None

def NSGAII(model_original,models, t, file):
    f_num = 2        
    model = copy.deepcopy(model_original)
    vehCapacity = model.vehCapacity
    for client in model.client_dict.values():
        client.customer_dict = {}
    x_num = len(model.client_dict)        
    x_list = list(model.client_dict)
    N = 50       
    max_gen = 100                   
    pc = 1        
    pm = 0.2        
    yita1 = 2              
    yita2 = 5            
    k = 3
    start_time = time.time()
    run_time = 0
    time_limit = 180
    
    os.makedirs(file +'/' + str(t)+'nsgaii-Results', exist_ok=True)
    filePath = file +'/' + str(t)+'nsgaii-Results'+'/'                
    clearFile(filePath,"models.txt")
    clearFile(filePath,"archive.txt")
    clearFile(filePath,"model_info.txt")
    
                                                             
    chromo = initial(N, model, x_num, x_list, f_num)
                                                        
    F1, chromo_non = non_domination_sort(N, chromo, f_num,
                                         x_num)                                                                                       
                                                          
    chromo = crowding_distance_sort(F1, chromo_non, f_num, x_num)
                                                            
    gen = 1
    while gen <= max_gen and (time.time() - start_time) < time_limit:
                                                                   
                              
                                                                                                 
                     
                           
                                     
        chromo_parent_1 = tournament_selection2(chromo, N)
        chromo_parent_2 = tournament_selection2(chromo, N)
        chromo_parent = chromo_parent_1 + chromo_parent_2
                  
        chromo_offspring = cross_mutation(chromo_parent, f_num, x_num, pc, pm, yita1, yita2, model)
        
                
                  
        combine_chromo = chromo + chromo_offspring
       
                 
        F2, combine_chromo1 = non_domination_sort(len(combine_chromo), combine_chromo, f_num, x_num)
                   
        combine_chromo2 = crowding_distance_sort(F2, combine_chromo1, f_num, x_num)
                     
        chromo = elitism(N, combine_chromo2, f_num, x_num)
        F1, chromo_non = non_domination_sort(N, chromo, f_num,
                                     x_num)  
                                                               
        chromo = crowding_distance_sort(F1, chromo_non, f_num, x_num)       
   
        if (gen % 10) == 0:
            print("%d gen has completed!\n" % gen)
        gen = gen + 1;
        run_time = time.time() - start_time
    print(f"Run time: {run_time}")

    num = 0
    archive = []
    pareto_front = F1[1]
    for i in pareto_front:
        s = Sol()
        s.solution_id = num+1
        s.cost_obj = chromo[i].f[0]
        s.workload_obj = chromo[i].f[1]
        s.route_list = chromo[i].route_list
        Multi_Obj(s, model)
        archive.append(s)
    
    for index, solution in enumerate(archive):
        writeFile(filePath, str(index+1) + "\n", _filePath="archive.txt")
        cost_obj, transcost, CO2cost, Time_Viocost, deliveryearn,fixcost, addtional_cost = solution.cost_items
        writeFile(filePath, f"Total cost:{cost_obj} -fixcost:{fixcost}-transcost:{transcost}- CO2cost:{ CO2cost} - Time_Viocost:{ Time_Viocost} - deliveryearnt:{deliveryearn} - addtional_cost:{ addtional_cost}\n", _filePath="archive.txt")
        writeFile(filePath, f"workload:{solution.workload_obj} \n", _filePath="archive.txt")
        writeFile(filePath, f"{'*' * 50} \n", _filePath="archive.txt")
    model.archive = archive
                                                
                          
    select_id, top_archive = Policy_3(archive)
    model.best_sol = archive[select_id]
                                                      
    cost_obj, transcost, CO2cost, Time_Viocost, deliveryearn, fixcost, addtional_cost = model.best_sol.cost_items
    writeFile(filePath, f"best solution: \n Total cost:{model.best_sol.cost_obj} \n workload_obj:{model.best_sol.workload_obj} \n fixcost:{fixcost}-transcost:{transcost}-CO2cost:{ CO2cost} - Time_Viocost:{ Time_Viocost} - deliveryearnt:{deliveryearn} - addtional_cost:{ addtional_cost} \n", _filePath="model_info.txt")
    writeFile(filePath, f"{'*' * 50} \n", _filePath="model_info.txt")
    for i in range(len(model.best_sol.route_list)):
        route = model.best_sol.route_list[i]
        tem_way = []
        for j in route.way:
            tem_way.append(j.id)
        writeFile(filePath, f"route id: {i+1} \n loading:{model.vehCapacity - route.loading} \t way:{str(tem_way)} \n {'*' * 50} \n" , _filePath="model_info.txt")
    writeFile(filePath, f"run time: {run_time} \n", _filePath="model_info.txt")
    return archive[select_id], run_time, archive


def im_NSGAII(model_original,models, t, file):
    f_num = 2        
    model = copy.deepcopy(model_original)
    vehCapacity = model.vehCapacity
    for client in model.client_dict.values():
        client.customer_dict = {}
    x_num = len(model.client_dict)        
    x_list = list(model.client_dict)
    N = 50       
    max_gen = 50                   
    pc = 1        
    psv = 0.9           
    pm = 0.2        
    yita1 = 2              
    yita2 = 5            
    k = 3
    local_search_prob = 0.8                                                 
    start_time = time.time()
    run_time = 0
    time_limit=180
    
    
    os.makedirs(file +'/' + str(t)+'im_nsgaii-Results', exist_ok=True)
    filePath = file +'/' + str(t)+'im_nsgaii-Results'+'/'                
    clearFile(filePath,"models.txt")
    clearFile(filePath,"archive.txt")
    clearFile(filePath,"model_info.txt")
    
                                                             
    chromo = initial(N, model, x_num, x_list, f_num)
                                                        
    F1, chromo_non = non_domination_sort(N, chromo, f_num,
                                         x_num)                                                                                       
                                                          
    chromo = crowding_distance_sort(F1, chromo_non, f_num, x_num)
                                                            
    gen = 1
    while gen <= max_gen and (time.time() - start_time) < time_limit:
                                                                   
                              
                                                                                                 
                     
                           
                                     
        chromo_parent_1 = tournament_selection2(chromo, N)
        chromo_parent_2 = tournament_selection2(chromo, N)
        chromo_parent = chromo_parent_1 + chromo_parent_2
                  
        chromo_offspring = cross_mutation(chromo_parent, f_num, x_num, pc, pm, yita1, yita2, model)
        
        if gen == max_gen:
                                                                          
            for i in range(len(chromo_offspring)):
                offspring_sol = chromo_offspring[i]    
                                                                   
                temp_sol = Sol()
                temp_sol.route_list = offspring_sol.route_list
                temp_sol.model = model
                temp_sol.cost_obj = offspring_sol.f[0]
                temp_sol.workload_obj = offspring_sol.f[1]
                Cal_Workobj(temp_sol, model)
                                                                        
                if random.random() < local_search_prob: 
                                        
                    improved_sol = hgs_local_search(temp_sol, model)

                                                                             
                    offspring_sol.route_list = improved_sol.route_list
                    f1 = improved_sol.cost_obj
                    f2 = improved_sol.workload_obj
                    offspring_sol.f = [f1, f2]
        
                
                  
        combine_chromo = chromo + chromo_offspring
       
                 
        F2, combine_chromo1 = non_domination_sort(len(combine_chromo), combine_chromo, f_num, x_num)
                   
        combine_chromo2 = crowding_distance_sort(F2, combine_chromo1, f_num, x_num)
                     
        chromo = elitism(N, combine_chromo2, f_num, x_num)
        F1, chromo_non = non_domination_sort(N, chromo, f_num,
                                     x_num)  
                                                              
        chromo = crowding_distance_sort(F1, chromo_non, f_num, x_num)      
        if (gen % 10) == 0:
            print("%d gen has completed!\n" % gen)
        gen = gen + 1;
    
    archive = []
    max_rank = math.ceil(0.2*len(F1))
    chromo_1 = []
    for i in range(1,len(F1)+1):
        pareto_front = F1[i]
        if i <= max_rank:
            for valuez in pareto_front:
                off_x = copy.deepcopy(chromo[int(valuez)])
                if random.random() < psv:
                    flag = 1
                    while flag == 1:
                        flag, off_xlist = SAVNS(off_x, model)
                        for a in off_xlist:
                            if not is_x_already_in_chromo(a.x, chromo_1):
                                chromo_1.append(a)
                else:
                    if not is_x_already_in_chromo(off_x, chromo_1):
                        chromo_1.append(off_x)
    run_time = time.time() - start_time    
    print(f"Run time: {run_time}")
    F1_1, chromo_non_1 = non_domination_sort(len(chromo_1), chromo_1, f_num, x_num)  

    num = 0
    pareto_front_1 = F1_1[1]
    for i in pareto_front_1:
        s = Sol()
        s.solution_id = num+1
        s.cost_obj = chromo_1[i].f[0]
        s.workload_obj = chromo_1[i].f[1]
        s.route_list = chromo_1[i].route_list
        Multi_Obj(s, model)
        archive.append(s)
    
    for index, solution in enumerate(archive):
        writeFile(filePath, str(index+1) + "\n", _filePath="archive.txt")
        cost_obj, transcost, CO2cost, Time_Viocost, deliveryearn,fixcost, addtional_cost = solution.cost_items
        writeFile(filePath, f"Total cost:{cost_obj} -fixcost:{fixcost}-transcost:{transcost}- CO2cost:{ CO2cost} - Time_Viocost:{ Time_Viocost} - deliveryearnt:{deliveryearn} - addtional_cost:{ addtional_cost}\n", _filePath="archive.txt")
        writeFile(filePath, f"workload:{solution.workload_obj} \n", _filePath="archive.txt")
        writeFile(filePath, f"{'*' * 50} \n", _filePath="archive.txt")
    model.archive = archive
                                                
                          
    select_id, top_archive = Policy_3(archive)
    model.best_sol = archive[select_id]
                                                      
    cost_obj, transcost, CO2cost, Time_Viocost, deliveryearn, fixcost, addtional_cost = model.best_sol.cost_items
    writeFile(filePath, f"best solution: \n Total cost:{model.best_sol.cost_obj} \n workload_obj:{model.best_sol.workload_obj} \n fixcost:{fixcost}-transcost:{transcost}-CO2cost:{ CO2cost} - Time_Viocost:{ Time_Viocost} - deliveryearnt:{deliveryearn} - addtional_cost:{ addtional_cost} \n", _filePath="model_info.txt")
    writeFile(filePath, f"{'*' * 50} \n", _filePath="model_info.txt")
    for i in range(len(model.best_sol.route_list)):
        route = model.best_sol.route_list[i]
        tem_way = []
        for j in route.way:
            tem_way.append(j.id)
        writeFile(filePath, f"route id: {i+1} \n loading:{model.vehCapacity - route.loading} \t way:{str(tem_way)} \n {'*' * 50} \n" , _filePath="model_info.txt")
    writeFile(filePath, f"run time: {run_time} \n", _filePath="model_info.txt")
    return archive[select_id], run_time, archive


"MOSA"
def MOSA(model, models, t, file):

                                              
    T_init, T_final, cr = 0.577078016, 0.12, 0.85
    nbr_total_iter = 100
    MAX_ARCHIVE     = 100                 
    MAX_RESULTS     = 1000
    LOG_FLUSH_EVERY = 20
    time_limit = 180
    k = 3                          
                                                

                 
    nbr_outer_iter = max(1, int(math.log(T_final / T_init) / math.log(cr)))
    nbr_inner_iter = max(1, int(nbr_total_iter / nbr_outer_iter))

    def prune_archive(archive):
        if len(archive) <= MAX_ARCHIVE: return archive
        archive.sort(key=lambda s: (s.cost_obj, s.workload_obj))
        return archive[:MAX_ARCHIVE]

    def safe_append_results(results, cost, wl):
        results.append({'cost_obj': cost, 'workload_obj': wl})
        if len(results) > MAX_RESULTS:
            del results[:-MAX_RESULTS]

           
    os.makedirs(f"{file}/{t}mosa-Results", exist_ok=True)
    filePath = f"{file}/{t}mosa-Results/"
    clearFile(filePath, "models.txt")
    clearFile(filePath, "archive.txt")
    clearFile(filePath, "model_info.txt")
    log_buffer = []

         
    start_time = time.time()
    run_time = 0.0
    modelNo = 0
    s = GenerateInitialSolution(model)
    local_p = 0.0
    cost_obj = Multi_Obj(s, model)
    workload_obj, _wl0 = Cal_Workobj(s, model)
    archive, results = [s], []
    safe_append_results(results, cost_obj, workload_obj)

    print(nbr_outer_iter)
    print(nbr_inner_iter)

    T_current = T_init
    outer_counter = 0

                   
    while outer_counter < nbr_outer_iter and modelNo < nbr_total_iter:
        if time.time() - start_time >= time_limit:
            break
        log_buffer.append(f"{'

        for inner_counter in range(nbr_inner_iter):
            if time.time() - start_time >= time_limit:
                break
            modelNo += 1
            if modelNo > nbr_total_iter:
                break
            if random.random() < local_p:
                s_prime = hgs_local_search(s, model)
            else:
                s_prime = s
            s_prime = GenerteNewSolution(s_prime, k, model)
            temcost_obj = Multi_Obj(s_prime, model)
            temworkload_obj, _ = Cal_Workobj(s_prime, model)

                                                      
            acceptModel = False
            if isDominate(s, s_prime):
                p_acc = accProb(s, s_prime, archive, T_current)
                if rndProb() < p_acc:
                    s = s_prime
                    acceptModel = True
            else:
                if isSolutionDominateArchive(s_prime, archive):
                    s = s_prime
                    archive = updateArchive(s_prime, archive)
                    acceptModel = True
                elif isArchiveDominateSolution(archive, s_prime):
                    a_star = random.choice(archive)
                    rnd01 = rndProb()
                    if isDominate(s_prime, s):
                        p_acc = accProb(a_star, s_prime, archive, T_current)
                        if rnd01 < p_acc:
                            s = s_prime
                            acceptModel = True
                        else:
                            s = a_star
                            acceptModel = True
                    elif not isDominate(s, s_prime):
                        p_acc = accProb(s, s_prime, archive, T_current)
                        if rnd01 < p_acc:
                            p_acc = accProb(a_star, s_prime, archive, T_current)
                            if rnd01 < p_acc:
                                s = s_prime
                                acceptModel = True
                            else:
                                s = a_star
                                acceptModel = True
                        else:
                            p_acc = accProb(a_star, s, archive, T_current)
                            if rnd01 >= p_acc:
                                s = a_star
                                acceptModel = True
                else:
                    s = s_prime
                    archive = updateArchive(s_prime, archive)
                    acceptModel = True
                                                              

            if acceptModel:
                archive = prune_archive(archive)
                log_buffer.append(f"[ACCEPT][{modelNo}] cost={s.cost_obj}, wl={s.workload_obj}\n")

                  
            safe_append_results(results, temcost_obj, temworkload_obj)

            if modelNo % LOG_FLUSH_EVERY == 0:
                if log_buffer:
                    writeFile(filePath, "".join(log_buffer))
                    log_buffer.clear()
                gc.collect()

                   
        if outer_counter < nbr_outer_iter:
            T_current *= cr
            outer_counter += 1
            run_time = time.time() - start_time

                
    if log_buffer:
        writeFile(filePath, "".join(log_buffer))
        log_buffer.clear()

    print(f"Run time: {run_time:.2f}s")

                    
    try:
        savelist(results, "MOSA_SOLS")
    except Exception as e:
        print(f"Pickle write Error: {e}")

          
    for index, solution in enumerate(archive):
        writeFile(filePath, str(index + 1) + "\n", _filePath="archive.txt")
        cost_obj, transcost, CO2cost, Time_Viocost, deliveryearn, fixcost, addtional_cost = solution.cost_items
        writeFile(
            filePath,
            (f"Total cost:{cost_obj} -fixcost:{fixcost}-transcost:{transcost}"
             f"- CO2cost:{CO2cost} - Time_Viocost:{Time_Viocost}"
             f" - deliveryearnt:{deliveryearn} - addtional_cost:{addtional_cost}\n"),
            _filePath="archive.txt"
        )
        writeFile(filePath, f"workload:{solution.workload_obj} \n", _filePath="archive.txt")
        writeFile(filePath, f"{'*' * 50} \n", _filePath="archive.txt")

         
    model.archive = archive
    select_id, top_archive = Policy_2(archive)
    model.best_sol = archive[select_id]

    cost_obj, transcost, CO2cost, Time_Viocost, deliveryearn, fixcost, addtional_cost = model.best_sol.cost_items
    writeFile(
        filePath,
        (f"best solution: \n"
         f" Total cost:{model.best_sol.cost_obj} \n"
         f" workload_obj:{model.best_sol.workload_obj} \n"
         f" fixcost:{fixcost}-transcost:{transcost}-CO2cost:{CO2cost}"
         f" - Time_Viocost:{Time_Viocost} - deliveryearnt:{deliveryearn}"
         f" - addtional_cost:{addtional_cost} \n"),
        _filePath="model_info.txt"
    )
    writeFile(filePath, f"{'*' * 50} \n", _filePath="model_info.txt")

    for i, route in enumerate(model.best_sol.route_list):
        tem_way = [node.id for node in route.way]
        writeFile(
            filePath,
            f"route id: {i+1} \n loading:{model.vehCapacity - route.loading} \t"
            f" way:{str(tem_way)} \n {'*' * 50} \n",
            _filePath="model_info.txt"
        )

    writeFile(filePath, f"run time: {run_time:.2f}s \n", _filePath="model_info.txt")
    return archive[select_id], run_time, archive


"MOSAVNS算法流程"
def MOSAVNS(model, models, t, file):

                                                
    T_init          = 0.577078016
    T_final         = 0.12
    cr              = 0.85
    nbr_total_iter  = 100                    
    kmax            = 6                       
    MAX_ARCHIVE     = 100                                   
    MAX_RESULTS     = 1000                          
    LOG_FLUSH_EVERY = 20                                 
    local_p = 0.0
    time_limit = 180
                                                   

                                  
                            
    nbr_outer_iter = max(1, int(math.log(T_final / T_init) / math.log(cr)))
    nbr_inner_iter = max(1, int(nbr_total_iter / nbr_outer_iter))

                               
    def prune_archive(archive):
        if len(archive) <= MAX_ARCHIVE:
            return archive
        archive.sort(key=lambda s: (s.cost_obj, s.workload_obj))
        return archive[:MAX_ARCHIVE]

    def safe_append_results(results, cost, wl):
        results.append({'cost_obj': cost, 'workload_obj': wl})
        if len(results) > MAX_RESULTS:
            del results[:-MAX_RESULTS]

                                 
    os.makedirs(f"{file}/{t}mosavns-Results", exist_ok=True)
    filePath = f"{file}/{t}mosavns-Results/"
    clearFile(filePath, "models.txt")
    clearFile(filePath, "archive.txt")
    clearFile(filePath, "model_info.txt")

                               
    start_time = time.time()
    run_time   = 0.0
    modelNo    = 0

    s = GenerateInitialSolution(model)
    cost_obj = Multi_Obj(s, model)
    workload_obj, _wl0 = Cal_Workobj(s, model)

    s_best  = s
    archive = [s]
    results = []
    safe_append_results(results, cost_obj, workload_obj)

    print(nbr_outer_iter)
    print(nbr_inner_iter)

                                 
    T_current    = T_init
    outer_counter = 0
    k             = 3
    log_buffer    = []

                            
    while outer_counter < nbr_outer_iter and modelNo < nbr_total_iter:
        if time.time() - start_time >= time_limit:
            break
        log_buffer.append(f"{'

                              
        k = 3

        for inner_counter in range(nbr_inner_iter):
            if time.time() - start_time >= time_limit:
                break
            modelNo += 1
            print(modelNo)
            if modelNo > nbr_total_iter:
                break

                        
            k = min(k + 1, kmax)

            if random.random() < local_p:
                s_prime = hgs_local_search(s, model)
            else:
                s_prime = s
            s_prime = GenerteNewSolution(s_prime, k, model)
            temcost_obj = Multi_Obj(s_prime, model)
            temworkload_obj, _ = Cal_Workobj(s_prime, model)

                                                               
            acceptModel = False
            if isDominate(s, s_prime):
                                         
                p_acc = accProb(s, s_prime, archive, T_current)
                if rndProb() < p_acc:
                    s = s_prime
                    acceptModel = True
            else:
                          
                if isSolutionDominateArchive(s_prime, archive):
                                           
                    s = s_prime
                    archive = updateArchive(s_prime, archive)
                    acceptModel = True
                elif isArchiveDominateSolution(archive, s_prime):
                                 
                    a_star = random.choice(archive)
                    rnd01  = rndProb()
                    if isDominate(s_prime, s):
                        p_acc = accProb(a_star, s_prime, archive, T_current)
                        if rnd01 < p_acc:
                            s = s_prime
                            acceptModel = True
                        else:
                            s = a_star
                            acceptModel = True
                    elif not isDominate(s, s_prime):
                        p_acc = accProb(s, s_prime, archive, T_current)
                        if rnd01 < p_acc:
                            p_acc = accProb(a_star, s_prime, archive, T_current)
                            if rnd01 < p_acc:
                                s = s_prime
                                acceptModel = True
                            else:
                                s = a_star
                                acceptModel = True
                        else:
                            p_acc = accProb(a_star, s, archive, T_current)
                            if rnd01 >= p_acc:
                                s = a_star
                                acceptModel = True
                                             
                else:
                                             
                    s = s_prime
                    archive = updateArchive(s_prime, archive)
                    acceptModel = True
                                                                          

                             
            if acceptModel:
                archive = prune_archive(archive)
                log_buffer.append(
                    f"[ACCEPT][{modelNo}] k={k} cost={s.cost_obj}, wl={s.workload_obj}\n"
                )

                          
            safe_append_results(results, temcost_obj, temworkload_obj)

                             
            if modelNo % LOG_FLUSH_EVERY == 0:
                if log_buffer:
                    writeFile(filePath, "".join(log_buffer))
                    log_buffer.clear()
                gc.collect()

                                           
        if getDominatedCount(s_best, archive) == 0:
            select_id, top_archive = Policy_2(archive)
            s_best = archive[select_id]
            if len(top_archive) > 0 and random.random() > 0.5:
                archive = top_archive               
            s = s_best
        else:
                                       
            s_best = random.choice(archive)

                   
        if outer_counter < nbr_outer_iter:
            T_current *= cr
            outer_counter += 1
            run_time = time.time() - start_time

                   
    if log_buffer:
        writeFile(filePath, "".join(log_buffer))
        log_buffer.clear()

    print(f"Run time: {run_time:.2f}s")

              
    try:
        savelist(results, "MOSA_SOLS")
    except Exception as e:
        print(f"Pickle write Error: {e}")

            
    for index, solution in enumerate(archive):
        writeFile(filePath, str(index + 1) + "\n", _filePath="archive.txt")
        cost_obj, transcost, CO2cost, Time_Viocost, deliveryearn, fixcost, addtional_cost = solution.cost_items
        writeFile(
            filePath,
            (f"Total cost:{cost_obj} -fixcost:{fixcost}-transcost:{transcost}"
             f"- CO2cost:{CO2cost} - Time_Viocost:{Time_Viocost}"
             f" - deliveryearnt:{deliveryearn} - addtional_cost:{addtional_cost}\n"),
            _filePath="archive.txt"
        )
        writeFile(filePath, f"workload:{solution.workload_obj} \n", _filePath="archive.txt")
        writeFile(filePath, f"{'*' * 50} \n", _filePath="archive.txt")

           
    model.archive = archive
    select_id, top_archive = Policy_2(archive)
    model.best_sol = archive[select_id]

    cost_obj, transcost, CO2cost, Time_Viocost, deliveryearn, fixcost, addtional_cost = model.best_sol.cost_items
    writeFile(
        filePath,
        (f"best solution: \n"
         f" Total cost:{model.best_sol.cost_obj} \n"
         f" workload_obj:{model.best_sol.workload_obj} \n"
         f" fixcost:{fixcost}-transcost:{transcost}-CO2cost:{CO2cost}"
         f" - Time_Viocost:{Time_Viocost} - deliveryearnt:{deliveryearn}"
         f" - addtional_cost:{addtional_cost} \n"),
        _filePath="model_info.txt"
    )
    writeFile(filePath, f"{'*' * 50} \n", _filePath="model_info.txt")

    for i, route in enumerate(model.best_sol.route_list):
        tem_way = [node.id for node in route.way]
        writeFile(
            filePath,
            f"route id: {i+1} \n loading:{model.vehCapacity - route.loading} \t"
            f" way:{str(tem_way)} \n {'*' * 50} \n",
            _filePath="model_info.txt"
        )

    writeFile(filePath, f"run time: {run_time:.2f}s \n", _filePath="model_info.txt")
    return archive[select_id], run_time, archive

    

"MOVNS算法流程"
def MOVNS(model, models, t, file):
    
                                                
    local_p = 0.0
    nbr_total_iter  = 100          
    nbr_inner_iter  = 3             
    kmax            = 6             
    MAX_ARCHIVE     = 100                       
    MAX_RESULTS     = 1000               
    LOG_FLUSH_EVERY = 20                          
    time_limit = 180
                                                   

                                
    def prune_archive(archive):
        if len(archive) <= MAX_ARCHIVE:
            return archive
        archive.sort(key=lambda sol: (sol.cost_obj, sol.workload_obj))
        return archive[:MAX_ARCHIVE]

    def safe_append_results(results, cost, wl):
        results.append({'cost_obj': cost, 'workload_obj': wl})
        if len(results) > MAX_RESULTS:
                                               
            del results[:-MAX_RESULTS]

                                 
    os.makedirs(f"{file}/{t}movns-Results", exist_ok=True)
    filePath = f"{file}/{t}movns-Results/"            
    clearFile(filePath, "models.txt")
    clearFile(filePath, "archive.txt")
    clearFile(filePath, "model_info.txt")

                               
    start_time = time.time()
    modelNo = 0
    run_time = 0.0

    s = GenerateInitialSolution(model)                    
    cost_obj = Multi_Obj(s, model)
    workload_obj, _workload_list = Cal_Workobj(s, model)

    s_best  = s
    archive = [s]                                            
    results = []
    safe_append_results(results, cost_obj, workload_obj)

    print(kmax)
    print(nbr_inner_iter)

                  
    log_buffer = []

                               
    k = 3
    inner_counter = 0

    while k <= kmax and modelNo < nbr_total_iter:
        if time.time() - start_time >= time_limit:
            break
                                        
        log_buffer.append(f"{'
        inner_counter = 0

        for inner_counter in range(nbr_inner_iter):
            if time.time() - start_time >= time_limit:
                break
                              
            modelNo += 1
            print(modelNo)
            if modelNo > nbr_total_iter:
                break

                              
            if random.random() < local_p:
                s_prime = hgs_local_search(s, model)
            else:
                s_prime = s
            s_prime = GenerteNewSolution(s_prime, k, model)
            temcost_obj = Multi_Obj(s_prime, model)
            temworkload_obj, _wl_list = Cal_Workobj(s_prime, model)

                                               
            acceptModel = False
            if isDominate(s_prime, s):
                s = s_prime
                acceptModel = True
            else:
                           
                if isSolutionDominateArchive(s_prime, archive):
                    s = s_prime
                    archive = updateArchive(s_prime, archive)
                    acceptModel = True
                else:
                                                  
                    s = s_prime
                    archive = updateArchive(s_prime, archive)
                    acceptModel = True

                             
            if acceptModel:
                archive = prune_archive(archive)

                                      
            safe_append_results(results, s_prime.cost_obj, s_prime.workload_obj)

                             
            if modelNo % LOG_FLUSH_EVERY == 0:
                log_buffer.append(f"[{modelNo}] k={k} cost={s.cost_obj}, wl={s.workload_obj}\n")
                      
                if log_buffer:
                    writeFile(filePath, "".join(log_buffer))
                    log_buffer.clear()
                           
                gc.collect()

                                       
        if k <= kmax:
                                                
            if getDominatedCount(s_best, archive) == 0:
                s = s_best
            k = min(k + 1, kmax)
            run_time = time.time() - start_time

                       
    if log_buffer:
        writeFile(filePath, "".join(log_buffer))
        log_buffer.clear()

    print(f"Run time: {run_time:.2f}s")

                                    
    try:
                                  
        savelist(results, "MOSA_SOLS")
    except Exception as e:
        print(f"Pickle write Error: {e}")

                                            
    for index, solution in enumerate(archive):
        writeFile(filePath, str(index + 1) + "\n", _filePath="archive.txt")
        cost_obj, transcost, CO2cost, Time_Viocost, deliveryearn, fixcost, addtional_cost = solution.cost_items
        writeFile(
            filePath,
            (f"Total cost:{cost_obj} -fixcost:{fixcost}-transcost:{transcost}"
             f"- CO2cost:{CO2cost} - Time_Viocost:{Time_Viocost}"
             f" - deliveryearnt:{deliveryearn} - addtional_cost:{addtional_cost}\n"),
            _filePath="archive.txt"
        )
        writeFile(filePath, f"workload:{solution.workload_obj} \n", _filePath="archive.txt")
        writeFile(filePath, f"{'*' * 50} \n", _filePath="archive.txt")

                                 
    model.archive = archive
                                                
    select_id, top_archive = Policy_2(archive)                     
    model.best_sol = archive[select_id]

                                                                      

    cost_obj, transcost, CO2cost, Time_Viocost, deliveryearn, fixcost, addtional_cost = model.best_sol.cost_items
    writeFile(
        filePath,
        (f"best solution: \n"
         f" Total cost:{model.best_sol.cost_obj} \n"
         f" workload_obj:{model.best_sol.workload_obj} \n"
         f" fixcost:{fixcost}-transcost:{transcost}-CO2cost:{CO2cost}"
         f" - Time_Viocost:{Time_Viocost} - deliveryearnt:{deliveryearn}"
         f" - addtional_cost:{addtional_cost} \n"),
        _filePath="model_info.txt"
    )
    writeFile(filePath, f"{'*' * 50} \n", _filePath="model_info.txt")

    for i, route in enumerate(model.best_sol.route_list):
        tem_way = [node.id for node in route.way]
        writeFile(
            filePath,
            f"route id: {i+1} \n loading:{model.vehCapacity - route.loading} \t"
            f" way:{str(tem_way)} \n {'*' * 50} \n",
            _filePath="model_info.txt"
        )

    writeFile(filePath, f"run time: {run_time:.2f}s \n", _filePath="model_info.txt")
    return archive[select_id], run_time, archive



