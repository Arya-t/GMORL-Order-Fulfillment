                       
from ENSGAII import *

def Greedy_NSGAII(model_original):
    f_num = 2        
    model = copy.deepcopy(model_original)
    vehCapacity = model.vehCapacity
    for client in model.client_dict.values():
        client.customer_dict = {}
    x_num = len(model.client_dict)        
    x_list = list(model.client_dict)
    N = 5       
    max_gen = 2                    
    pc = 1        
    psv = 0.6           
    pm = 0.2        
    yita1 = 2              
    yita2 = 5            
    k = 3
    local_search_prob = 0.2                                                 
    start_time = time.time()
    run_time = 0    
    
                                                             
    chromo = initial(N, model, x_num, x_list, f_num)
                                                        
    F1, chromo_non = non_domination_sort(N, chromo, f_num,x_num)                                                                                       
                                                          
    chromo = crowding_distance_sort(F1, chromo_non, f_num, x_num)
                                                            
    gen = 1
    while (gen <= max_gen and run_time < 300):
                           
                                     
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
                temp_sol = GenerteNewSolution(temp_sol,k,model)       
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
                                                            
        gen = gen + 1;
        run_time = time.time() - start_time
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
                        flag, off_xlist = SAVNS(off_x, model, T_init = 0.577078016, T_final = 0.3, cr = 0.9, nbr_total_iter = 10)
                        for a in off_xlist:
                            if not is_x_already_in_chromo(a.x, chromo_1):
                                chromo_1.append(a)
                else:
                    if not is_x_already_in_chromo(off_x, chromo_1):
                        chromo_1.append(off_x)

    F1_1, chromo_non_1 = non_domination_sort(len(chromo_1), chromo_1, f_num, x_num)  

    num = 0

    pareto_front_1 = F1_1[1]
    f1 = []
    for i in pareto_front_1:
        s = Sol()
        s.solution_id = num+1
        s.cost_obj = chromo_1[i].f[0]
        s.workload_obj = chromo_1[i].f[1]
        s.route_list = chromo_1[i].route_list
        Multi_Obj(s, model)
        archive.append(s)

    model.archive = archive
    select_id, top_archive = Policy_2(archive)
    model.best_sol = archive[select_id]
    return archive[select_id]
