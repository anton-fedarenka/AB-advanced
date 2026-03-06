import numpy as np
import pandas as pd


def select_stratified_groups(data, strat_columns, group_size, weights=None, seed=None):
    """
    Select stratified groups for the experiment.

    :data - pd.DataFrame, contains attributes for stratification.
    :strat_columns - List[str], columns to stratify. 
    :group_size - int.
    "weights - dict, a dictionary of strata weights {strat: weight}, where strat is either a tuple of strata element values, 
        e.g., for strat_columns=['os', 'gender', 'birth_year'] it would be ('ios', 'man', 1992), or just a string/number. 
        If None, weights are determined as the proportion of strata in the dataframe.
    :seed - int, random seed. 

    return (data_pilot, data_control) - 2 dataframes of the same format as the data for the pilot and control groups.
    """
    np.random.seed(seed)

    if len(strat_columns) > 1:
        fin_weights = data.loc[:,strat_columns].value_counts(normalize=True).to_dict()
    else:
        fin_weights = data.loc[:,strat_columns[0]].value_counts(normalize=True).to_dict()

    if weights is not None:
        fin_weights.update(weights)

    inds_pilot = []
    inds_control = []

    for w_key, w_val in fin_weights.items():
        stratum_size =  int(round(group_size * w_val))
        inds = np.random.choice(data[(data[strat_columns] == w_key).all(axis=1)].index, 
                                size = 2 * stratum_size,
                                replace = False)
        inds_pilot.append(inds[:stratum_size])
        inds_control.append(inds[stratum_size:])
        
    df_pilot = data.loc[np.concatenate(inds_pilot)[:group_size]] #.reset_index(drop=True)
    df_control = data.loc[np.concatenate(inds_control)[:group_size]] #.reset_index(drop=True)

    return df_pilot, df_control