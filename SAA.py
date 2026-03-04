                       

from ENSGAII import *
            
def SAA_func(model,models,t_float,simu_num):
    influ = 0
    frequency = model.frequency
    intensity = model.intensity
    t = int(t_float)
    if t < len(models):
                      
        client_dict = copy.deepcopy(model.client_dict)
                       
        num_demand = {}                     
        delay_num = {}
        for num in range(simu_num):
                           
            record = {}
            for current in range(t, len(models)):
                              
                stations = {}
                p_demand = {}
                
                for i in range(1, len(client_dict) + 1):            
                    client = client_dict[i] 
                    customer_dict = client.customer_dict
                    stations[client.id] = len(customer_dict)
                    pd = {}                      
                             
                    if intensity == 1:
                        peak_purchase_prob = 0.7
                                     
                        a_f = 5
                        b_f = 1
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
                                                                   
                        if (current+1) != 2 and (current+1) != 6 and (current+1) != 12 and (current+1) != 14:
                            "使用β分布来生成单个customer在本轮购买下单的概率，保证整体而言购买率为40%"
                            overall_purchase_prob = offpeak_purchase_prob          
                                         
                            a = 2
                            b = 5
                        else:
                            overall_purchase_prob = peak_purchase_prob          
                                         
                            a = a_f
                            b = b_f
                        if (current+1) == 13 or (current+1) == 11 or (current+1) == 1 or (current+1) == 5:
                            overall_purchase_prob = low_purchase_prob          
                                         
                            a = 3
                            b = 17
                                           
                    if frequency == 2:
                        if (current+1) != 2 and (current+1) != 6 and (current+1) != 9 and (current+1) != 12 and (current+1) != 15:
                            "使用β分布来生成单个customer在本轮购买下单的概率，保证整体而言购买率为40%"
                            overall_purchase_prob = offpeak_purchase_prob          
                                         
                            a = 2
                            b = 5
                        else:
                            overall_purchase_prob = peak_purchase_prob          
                                         
                            a = a_f
                            b = b_f
                        if (current+1) == 1 or (current+1) == 3 or (current+1) == 5 or (current+1) ==8 or (current+1) == 11 or (current+1) == 14:
                            overall_purchase_prob = low_purchase_prob          
                                         
                            a = 3
                            b = 17
                    else:
                        if (current+1) != 2 and (current+1) != 4 and (current+1) != 6 and  (current+1) != 9 and (current+1) != 12 and (current+1) != 15:
                            "使用β分布来生成单个customer在本轮购买下单的概率，保证整体而言购买率为40%"
                            overall_purchase_prob = offpeak_purchase_prob          
                                         
                            a = 2
                            b = 5
                        else:
                            overall_purchase_prob = peak_purchase_prob          
                                         
                            a = a_f
                            b = b_f
                        if (current+1) == 1 or (current+1) ==3 or (current+1) == 5 or (current+1) == 8 or (current+1) == 11 or (current+1) == 14:
                            overall_purchase_prob = low_purchase_prob          
                                         
                            a = 3
                            b = 17
                                           
                    purchase_probs = beta.rvs(a, b, size=len(client.customer_dict))           
                                     
                    adjusted_purchase_probs = purchase_probs * (overall_purchase_prob / np.mean(purchase_probs))
                        
                    for j in customer_dict:
                        "随机性程度"
                                                                     
                                                                     
                                                                   
                                           
                        if customer_dict[j].order_dict[current] == 0:
                            order_prob = min(adjusted_purchase_probs[j-1]+influ*(current+1),1)  
                                                                            
                        else:
                            order_prob = min(adjusted_purchase_probs[j-1] + influ*(current+1) + customer_dict[j].pse,1)                  
                                                                                                 
                        if order_prob <0:
                            order_prob = 0
                        pd[j] = float(order_prob)
                    p_demand[client.id] = pd
                                       
                demands = np.zeros((1, len(p_demand)))
                for j, s_p_demand in p_demand.items():               
                    order_prob = np.random.binomial(n=1, p=list(s_p_demand.values()), size=(1, len(s_p_demand)))
                    for cus in range(len(order_prob[0,:])-1):
                        if order_prob[0,cus] > 0:
                            client_dict[j].customer_dict[cus+1].order_dict[current+1] == 1
                    demands[:,j-1] = order_prob.sum(axis=1)                            
                record[current + 1] = demands          
            for i in range(1, len(client_dict) + 1):                               
                    client = client_dict[i] 
                    customer_dict = client.customer_dict
                    for j in customer_dict:
                        customer_dict[j].order_dict = copy.deepcopy(model.client_dict[i].customer_dict[j].order_dict)
            num_demand[num] = record
    
                        
        demand_t = {}                          
        demand_d = {}
        delay_num = {}                      
        mean_demand = []                  
        for j in client_dict:
            demand_d[j] = 0            
        for m in range(t+1, len(models)+1):
            demand_t[m] = copy.deepcopy(demand_d)
        for num in range(simu_num):
            record = num_demand[num]                            
            for m in record:                              
                demand_d = demand_t[m]
                deliver_stations = record[m]             
                for i in range(len(deliver_stations[0,:])):
                    per_station = deliver_stations[0,i]
                    demand_d[i+1] = demand_d[i+1] + per_station
                    
        for subdict in demand_t.values():
            for sta in subdict:
                subdict[sta] = int(subdict[sta] / simu_num)
                          
        for i in client_dict:
            total_demand = model.client_dict[i].demand
            for m in demand_t:
                total_demand = total_demand + demand_t[m][i]
            delay_num[i] = int(max(model.client_dict[i].demand - total_demand/(len(demand_t)+1),0))
            mean_demand.append(int(total_demand/(len(demand_t)+1)))
                             
        sum_all = sum(v for i in demand_t.values() for v in i.values()) + sum(v.demand for v in client_dict.values())
        all_mean = int(sum_all/(len(demand_t)+1))
    else:
        demand_t = 0
        delay_num = 0
        mean_demand = 0
        all_mean = 0
    return demand_t, delay_num, mean_demand, all_mean

def SAA_m1(model,models,t_float,simu_num): 
    influ = 0
    frequency = model.frequency
    intensity = model.intensity
    t = int(t_float)
    if t < len(models):
                      
        client_dict = copy.deepcopy(model.client_dict)
                       
        num_demand = {}                     
        delay_num = {}
        for num in range(simu_num):
                           
            record = {}
            for current in range(t, len(models)):
                              
                stations = {}
                p_demand = {}
                
                for i in range(1, len(client_dict) + 1):            
                    client = client_dict[i] 
                    customer_dict = client.customer_dict
                    stations[client.id] = len(customer_dict)
                    pd = {}                      
                             
                    if intensity == 1:
                        peak_purchase_prob = 0.7
                                     
                        a_f = 5
                        b_f = 1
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
                        if (current+1) != 2 and (current+1) != 6:
                                                                                                               
                            "使用β分布来生成单个customer在本轮购买下单的概率，保证整体而言购买率为40%"
                            overall_purchase_prob = offpeak_purchase_prob          
                                         
                            a = 2
                            b = 5
                        else:
                            overall_purchase_prob = peak_purchase_prob          
                                         
                            a = a_f
                            b = b_f
                        if (current+1) == 13 or (current+1) == 11 or (current+1) == 1 or (current+1) == 5:
                            overall_purchase_prob = low_purchase_prob          
                                         
                            a = 3
                            b = 17
                                           
                    if frequency == 2:
                        if (current+1) != 2 and (current+1) != 6 and (current+1) != 9 and (current+1) != 12 and (current+1) != 15:
                            "使用β分布来生成单个customer在本轮购买下单的概率，保证整体而言购买率为40%"
                            overall_purchase_prob = offpeak_purchase_prob          
                                         
                            a = 2
                            b = 5
                        else:
                            overall_purchase_prob = peak_purchase_prob          
                                         
                            a = a_f
                            b = b_f
                        if (current+1) == 1 or (current+1) == 3 or (current+1) == 5 or (current+1) ==8 or (current+1) == 11 or (current+1) == 14:
                            overall_purchase_prob = low_purchase_prob          
                                         
                            a = 3
                            b = 17
                    else:
                        if (current+1) != 2 and (current+1) != 4 and (current+1) != 6 and  (current+1) != 9 and (current+1) != 12 and (current+1) != 15:
                            "使用β分布来生成单个customer在本轮购买下单的概率，保证整体而言购买率为40%"
                            overall_purchase_prob = offpeak_purchase_prob          
                                         
                            a = 2
                            b = 5
                        else:
                            overall_purchase_prob = peak_purchase_prob          
                                         
                            a = a_f
                            b = b_f
                        if (current+1) == 1 or (current+1) ==3 or (current+1) == 5 or (current+1) == 8 or (current+1) == 11 or (current+1) == 14:
                            overall_purchase_prob = low_purchase_prob          
                                         
                            a = 3
                            b = 17
                                                  
                    if client.zone == 1 or client.zone == 4:
                        if (current+1) !=2 and (current+1) != 6:
                            if (current+1) == 4:           
                                overall_purchase_prob = peak_purchase_prob
                                a = a_f
                                b = b_f
                                           
                    purchase_probs = beta.rvs(a, b, size=len(client.customer_dict))           
                                     
                    adjusted_purchase_probs = purchase_probs * (overall_purchase_prob / np.mean(purchase_probs))
                        
                    for j in customer_dict:
                        "随机性程度"
                                                                     
                                                                     
                                                                   
                                           
                        if customer_dict[j].order_dict[current] == 0:
                            order_prob = min(adjusted_purchase_probs[j-1]+influ*(current+1),1)  
                                                                            
                        else:
                            order_prob = min(adjusted_purchase_probs[j-1] + influ*(current+1) + customer_dict[j].pse,1)                  
                                                                                                 
                        if order_prob <0:
                            order_prob = 0
                        pd[j] = float(order_prob)
                    p_demand[client.id] = pd
                                       
                demands = np.zeros((1, len(p_demand)))
                for j, s_p_demand in p_demand.items():               
                    order_prob = np.random.binomial(n=1, p=list(s_p_demand.values()), size=(1, len(s_p_demand)))
                    for cus in range(len(order_prob[0,:])-1):
                        if order_prob[0,cus] > 0:
                            client_dict[j].customer_dict[cus+1].order_dict[current+1] == 1
                    demands[:,j-1] = order_prob.sum(axis=1)                            
                record[current + 1] = demands          
            for i in range(1, len(client_dict) + 1):                               
                    client = client_dict[i] 
                    customer_dict = client.customer_dict
                    for j in customer_dict:
                        customer_dict[j].order_dict = copy.deepcopy(model.client_dict[i].customer_dict[j].order_dict)
            num_demand[num] = record
    
                        
        demand_t = {}                          
        demand_d = {}
        delay_num = {}                      
        mean_demand = []                  
        for j in client_dict:
            demand_d[j] = 0            
        for m in range(t+1, len(models)+1):
            demand_t[m] = copy.deepcopy(demand_d)
        for num in range(simu_num):
            record = num_demand[num]                            
            for m in record:                              
                demand_d = demand_t[m]
                deliver_stations = record[m]             
                for i in range(len(deliver_stations[0,:])):
                    per_station = deliver_stations[0,i]
                    demand_d[i+1] = demand_d[i+1] + per_station
                    
        for subdict in demand_t.values():
            for sta in subdict:
                subdict[sta] = int(subdict[sta] / simu_num)
                          
        for i in client_dict:
            total_demand = model.client_dict[i].demand
            for m in demand_t:
                total_demand = total_demand + demand_t[m][i]
            delay_num[i] = int(max(model.client_dict[i].demand - total_demand/(len(demand_t)+1),0))
            mean_demand.append(int(total_demand/(len(demand_t)+1)))
                             
        sum_all = sum(v for i in demand_t.values() for v in i.values()) + sum(v.demand for v in client_dict.values())
        all_mean = int(sum_all/(len(demand_t)+1))
    else:
        demand_t = 0
        delay_num = 0
        mean_demand = 0
        all_mean = 0
    return demand_t, delay_num, mean_demand, all_mean

def _per_type_shapes_and_target(intensity, cls_):
    if intensity == 1:
        peak_prob, a_f, b_f = 0.70, 5, 1
    elif intensity == 2:
        peak_prob, a_f, b_f = 0.80, 15, 5
    else:
        peak_prob, a_f, b_f = 0.90, 100, 2
    off_prob, low_prob = 0.32, 0.16

    if cls_ == 'peak': return a_f, b_f, peak_prob
    if cls_ == 'low':  return 3, 17,  low_prob
    return 2, 5, off_prob            

def _calendar_class(period, peak_set, low_set):
    if period in peak_set: return 'peak'
    if period in low_set:  return 'low'
    return 'off'

def _simulate_one_type(models, t_start, simu_num, type_id):
    model = models[int(t_start)]
    T = len(models)

                                    
    if type_id == 1:
        peak_set = getattr(models[1], 'd1_peak', {2, 6})
        low_set  = getattr(models[1], 'd1_low',  {1, 5})
        intensity = getattr(models[1], 'intensity1', getattr(models[1], 'intensity', 1))
        order_key = 'order1_dict'
        demand_attr = 'demand1'
    else:
        peak_set = getattr(models[1], 'd2_peak', {3, 7})
        low_set  = getattr(models[1], 'd2_low',  {4, 8})
        intensity = getattr(models[1], 'intensity2', getattr(models[1], 'intensity', 1))
        order_key = 'order2_dict'
        demand_attr = 'demand2'

                                                                             
    client_dict = copy.deepcopy(model.client_dict)

                                                                                                  
    num_demand = {}
    for s in range(simu_num):
        record = {}
                                                                                 
        for current in range(int(t_start), T):
            p = current + 1                                    
                                                                                  
            p_demand = {}                                
            for cid, client in client_dict.items():
                custs = client.customer_dict
                cls_ = _calendar_class(p, peak_set, low_set)
                a, b, target_prob = _per_type_shapes_and_target(intensity, cls_)

                                                                         
                base = beta.rvs(a, b, size=len(custs))
                scale = target_prob / (np.mean(base) if np.mean(base) > 0 else 1e-9)
                adjusted = np.clip(base * scale, 0.0, 1.0)

                pd = {}
                for j, cu in custs.items():
                    last_flag = cu.__getattribute__(order_key)[current]       
                                                                     
                    if last_flag == 0:
                        order_prob = min(adjusted[j-1], 1.0)
                    else:
                        order_prob = min(adjusted[j-1] + cu.pse, 1.0)
                    if order_prob < 0: order_prob = 0.0
                    pd[j] = float(order_prob)
                p_demand[cid] = pd

                                                    
            demands = np.zeros((1, len(p_demand)), dtype=np.float64)
            for idx, (cid, per_cust_probs) in enumerate(sorted(p_demand.items(), key=lambda x: x[0])):
                probs = list(per_cust_probs.values())
                                                                     
                orders = np.random.binomial(1, probs, size=(1, len(probs)))
                                                                         
                for cus_idx, flag in enumerate(orders[0, :], start=1):
                    if flag > 0:
                        client_dict[cid].customer_dict[cus_idx].__getattribute__(order_key)[p] = 1
                demands[0, idx] = orders.sum(axis=1)
            record[p] = demands

                                                                                     
        for cid, client in client_dict.items():
            for j, cu in client.customer_dict.items():
                cu.__setattr__(order_key, copy.deepcopy(models[int(t_start)].client_dict[cid].customer_dict[j].__getattribute__(order_key)))
        num_demand[s] = record

                                                         
    client_ids_sorted = sorted(models[1].client_dict.keys())
    zeros_dict = {cid: 0 for cid in client_ids_sorted}
    demand_t_type = {p: copy.deepcopy(zeros_dict) for p in range(int(t_start)+1, T+1)}

    for s, rec in num_demand.items():
        for p, arr in rec.items():
            per_dict = demand_t_type[p]
            for idx, cid in enumerate(client_ids_sorted):
                per_dict[cid] += int(arr[0, idx])

    for p in demand_t_type:
        for cid in demand_t_type[p]:
            demand_t_type[p][cid] = int(demand_t_type[p][cid] / simu_num)

                                                                                        
    delay_num_type = {}
    mean_demand_type = []
    for cid in client_ids_sorted:
                                                                     
        cur_d = getattr(models[int(t_start)].client_dict[cid], demand_attr)
        total_d = cur_d + sum(demand_t_type[p][cid] for p in demand_t_type)
        mean_ci = int(total_d / (len(demand_t_type) + 1))
                                                                             
        delay_num_type[cid] = int(max(cur_d - mean_ci, 0))
        mean_demand_type.append(mean_ci)

                                      
    sum_future = sum(v for per in demand_t_type.values() for v in per.values())
    sum_current = sum(getattr(models[int(t_start)].client_dict[cid], demand_attr) for cid in client_ids_sorted)
    all_mean_type = int((sum_future + sum_current) / (len(demand_t_type) + 1))

    return demand_t_type, delay_num_type, mean_demand_type, all_mean_type

def SAA_m2(model, models, t_float, simu_num):
    t = int(t_float)
    if t >= len(models):
        return {}, {}, {}, {}, np.array([]), 0, 0

    demand_t1, delay_num1, mean_demand1, all_mean1 = _simulate_one_type(models, t, simu_num, type_id=1)
    demand_t2, delay_num2, mean_demand2, all_mean2 = _simulate_one_type(models, t, simu_num, type_id=2)

    return demand_t1, demand_t2, mean_demand1, mean_demand2