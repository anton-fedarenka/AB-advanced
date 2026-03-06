import numpy as np

def get_bernoulli_confidence_interval(values: np.array):
    """
    The confidence interval for the Bernoulli distributed variables is calculated.

        :param values: array of ones and zeros 
        :return (left_bound, right_bound): confidence interval bounds
    """
    z = 1.96 # z-value approximation for significance level alpha = 0.05 ()
    mu = np.mean(values)
    sigma = np.std(values)
    n = values.size
    
    a = np.clip(mu - z * sigma/np.sqrt(n), 0, 1)
    b = np.clip(mu + z * sigma/np.sqrt(n), 0, 1)
    
    return a, b