import numpy as np
import pandas as pd


def calculate_metric(
    df, value_name, user_id_name, list_user_id, date_name, period, metric_name
):
    """
    Calculating the metric value for a list of users for a specified period.
    
    df - pd.DataFrame, 
    value_name - str, column with values for target metric calculation 
    user_id_name - str, column with user ids
    list_user_id - List[int], list of user ids for which metrics need to be calculated
    date_name - str, column with dates
    period - dict, a dictionary containing the start and end dates of the period for which metrics need to be calculated. 
        Example: {'begin': '2020-01-01', 'end': '2020-01-08'}. 
        The start date of the period is included in the required half-interval, 
        but the end date is not, i.e. '2020-01-01' <= date < '2020-01-08'.
    metric_name - str, required metric name

    return - pd.DataFrame, the number of rows must be equal to the number of elements in the list_user_id.
    """
    date_mask = (df[date_name] >= period['begin']) & (df[date_name] < period['end'])
    id_mask = (df[user_id_name].isin(list_user_id))
    df_ = df.loc[date_mask & id_mask]
    df_res = (
        df_.groupby(user_id_name)
        .agg({value_name:'sum'})
        .reindex(list_user_id)
        .reset_index()
        .fillna(0)
        .rename(columns = {value_name: metric_name})
    )        
    return df_res


def calculate_metric_cuped(
    df, value_name, user_id_name, list_user_id, date_name, periods, metric_name
):
    """
    Calculating the pilot-time metrics, covariat, and the transformed cuped metric. 
    df - pd.DataFrame, the data
    value_name - str, column with values for target metric calculation 
    user_id_name - str, column with user ids
    list_user_id - List[int], list of user ids for which metrics need to be calculated
    date_name - str, column with dates
    periods - dict, dictionary with start and end dates of pilot and pre-pilot periods.
        Example, {
            'prepilot': {'begin': '2020-01-01', 'end': '2020-01-08'},
            'pilot': {'begin': '2020-01-08', 'end': '2020-01-15'}
        }.
        The start date of the period is included in the required half-interval, 
        but the end date is not, i.e. '2020-01-01' <= date < '2020-01-08'.
    metric_name - str, required metric name

    return - pd.DataFrame, with columns
        [user_id_name, metric_name, f'{metric_name}_prepilot', f'{metric_name}_cuped'],
        the number of rows must be equal to the number of elements in the list_user_id.
    """
    df_pilot = calculate_metric(df,value_name, user_id_name, list_user_id, date_name, periods['pilot'], metric_name)
    df_pilot = df_pilot.merge(
        calculate_metric(df,value_name, user_id_name, list_user_id, date_name, periods['prepilot'], f'{metric_name}_prepilot'), 
        on=user_id_name
    )
    covariance = np.cov(df_pilot[f'{metric_name}_prepilot'], df_pilot[metric_name])[0, 1]
    variance = np.var(df_pilot[f'{metric_name}_prepilot'])
    theta = covariance/variance

    df_pilot[f'{metric_name}_cuped'] = df_pilot[metric_name] - theta * df_pilot[f'{metric_name}_prepilot']
    
    return df_pilot