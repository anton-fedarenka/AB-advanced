import numpy as np
import pandas as pd
from scipy.stats import ttest_ind


def estimate_first_type_error(df_pilot_group, df_control_group, metric_name, alpha=0.05, n_iter=10000, seed=None):
    """
    Estimating Type I error using bootstrap method.

    df_pilot_group - pd.DataFrame, pilot group 
    df_control_group - pd.DataFrame, control group
    metric_name - str, column with metric 
    alpha - float, significance level 
    n_iter - int, bootstrap iteration number
    seed - int or None, random seed

    return - float, type I error
    """
    results = []
    
    for _ in range(n_iter):
        a1 = df_control_group[metric_name].sample(frac=1, replace=True, random_state=seed)
        a2 = df_pilot_group[metric_name].sample(frac=1, replace=True, random_state=seed)

        _, pvalue = ttest_ind(a1, a2)        
        results.append(int(pvalue < alpha))

    return np.mean(results)