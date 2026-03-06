import numpy as np
import pandas as pd
from scipy.stats import norm

def estimate_sample_size(df, metric_name, effects, alpha=0.05, beta=0.2):
    """
    Estimating sample size for different effects.

    df - pd.DataFrame, the data
    metric_name - str, target metric
    effects - List[float], list of effects to analyze. For example, [1.03] is an increase of 3%
    alpha - float, type I error
    beta - float, type II error

    return - pd.DataFrame with columns ['effect', 'sample_size']    
    """
    t_alpha = norm.ppf(1 - alpha/2, loc=0, scale=1)
    t_beta = norm.ppf(1 - beta, loc=0, scale=1)
    z_scores_sum_squared = (t_alpha + t_beta) ** 2

    data_mu = df[metric_name].mean()
    data_var = df[metric_name].var(ddof=0)

    res_dict = {
        'effect': [],
        'sample_size': []}

    for eff in effects:
        epsilon = (eff - 1) * data_mu
        sample_size = int(
            np.ceil(
                z_scores_sum_squared * (2 * data_var) / (epsilon ** 2)
            )
        )
        res_dict['effect'].append(eff)
        res_dict['sample_size'].append(sample_size)
    
    return pd.DataFrame(res_dict)