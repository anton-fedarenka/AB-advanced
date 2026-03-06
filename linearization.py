import pandas as pd
import numpy as np

def calculate_linearized_metric(
    df, value_name, user_id_name, list_user_id, date_name, period, metric_name, kappa=None
):
    """Вычисляет значение линеаризованной метрики для списка пользователей в определённый период.
    The value of a linearized metric is calculated for a list of users in a specified period.
    
    df - pd.DataFrame, data
    value_name - str, column with values for target metric calculation 
    user_id_name - str, column with user ids
    list_user_id - List[int], list of user ids for which metrics need to be calculated
    date_name - str, column with dates
    period - dict, a dictionary containing the start and end dates of the period for which metrics need to be calculated. 
        Example: {'begin': '2020-01-01', 'end': '2020-01-08'}. 
        The start date of the period is included in the required half-interval, 
        but the end date is not, i.e. '2020-01-01' <= date < '2020-01-08'.
    metric_name - str, required metric name
    kappa - float, coefficient in the linearization function.
            If None, then calculate the ratio metric based on the available data.

    return - pd.DataFrame, with columns [user_id_name, metric_name],
             the number of rows must be equal to the number of elements in the list_user_id.
    """
    date_mask = (df[date_name] >= period['begin']) & (df[date_name] < period['end'])
    id_mask = (df[user_id_name].isin(list_user_id))
    df_ = df.loc[date_mask & id_mask]

    sum_value_name = f'{value_name}_sum'
    count_value_name = f'{value_name}_count'

    df_res = (
        df_.
        groupby(user_id_name)[value_name]
        .agg(['sum','count'])
        .rename(columns = {'sum':sum_value_name, 'count':count_value_name})
        .reindex(list_user_id)
        .fillna(0)
        .reset_index()
    )

    if kappa is None:
        kappa = df_res[sum_value_name].sum() / df_res[count_value_name].sum()

    df_res[metric_name] = df_res[sum_value_name] - kappa * df_res[count_value_name]

    return df_res[[user_id_name, metric_name]]
    