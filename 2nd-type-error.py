import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

def estimate_second_type_error(df_pilot_group, df_control_group, metric_name, effects, alpha=0.05, n_iter=10000, seed=None):
    """Оцениваем ошибки второго рода.
    Estimating Type I error using bootstrap method.

    Bootstrapping is performed from the data of the pilot and control groups, 
    the effect is added to the data of the pilot group, 
    and the proportion of cases where there are no significant effects is estimated.
    
    df_pilot_group - pd.DataFrame, pilot group 
    df_control_group - pd.DataFrame, control group
    metric_name - str, column with metric 
    effects - List[float], list of effect sizes ([1.03] - an increase of 3%).
    alpha - float, significance level 
    n_iter - int, bootstrap iteration number
    seed - int or None, random seed

    return - dict, {effect_size: type_II_error}
    """
    results = {}    
    control_data = df_control_group[metric_name]

    for eff in effects: 
        second_errs = []
        pilot_data = df_pilot_group[metric_name] * eff

        for _ in range(n_iter):
            a = control_data.sample(frac=1, replace=True, random_state=seed)
            b = pilot_data.sample(frac=1, replace=True, random_state=seed)
    
            _, pvalue = ttest_ind(a, b)        
            second_errs.append(int(pvalue > alpha))
        
        results[eff] = np.mean(second_errs)
    
    return results