import numpy as np
import pandas as pd


def calculate_sales_metrics(df, cost_name, date_name, sale_id_name, period, filters=None):
    """Calculating sales metrics: 
        - total revenue;
        - number of purchases;
        - average order value;
        - average number of items per purchase.
    
    df - pd.DataFrame. Example:
        pd.DataFrame(
            [[820, '2021-04-03', 1, 213]],
            columns=['cost', 'date', 'sale_id', 'shop_id']
        )
    cost_name - str, product cost;
    date_name - str, date of purchase;
    sale_id_name - str, purchase id; 
    period - dict, start and end dates of the pilot;
        Example, {'begin': '2020-01-01', 'end': '2020-01-08'}.
        The start date of the period is included in the half-interval, but the end date is not,
        i.e. '2020-01-01' <= date < '2020-01-08'.
    filters - dict, The key is the field to filter, the value is the list of values to leave. 
        For example, {'user_id': [111, 123, 943]}.
        If None, to not filter.

    return - pd.DataFrame, the indexes are the dates from the specified period sorted in ascending order,
        columns are metrics required: ['revenue', 'number_purchases', 'average_check', 'average_number_items'].
        column data format is float, index data format is datetime64[ns].
    """
    df[date_name] = pd.to_datetime(df[date_name])

    date_mask = (df[date_name] >= period['begin']) & (df[date_name] < period['end'])
    df_ = df.loc[date_mask]

    date_range = pd.date_range(period['begin'], period['end'], freq = 'D', closed='left')
    
    if filters is not None:
        for filt_key, filt_values in filters.items():
            mask = df_[filt_key].isin(filt_values)
            df_ = df_.loc[mask]

    df_res = (
        df_
        .groupby([date_name, sale_id_name], as_index=False)
        .agg(
            check = (cost_name, 'sum'),
            n_goods = (cost_name, 'count')
        )
        .groupby(date_name)
        .agg(
            revenue = ('check', 'sum'),
            number_purchases = (sale_id_name, 'count'),
            average_check = ('check', 'mean'),
            average_number_items = ('n_goods', 'mean')
        )
        .reindex(labels=date_range)
        .fillna(0)
        .sort_index()
    )
    
    df_res['number_purchases'] = df_res.number_purchases.astype(float)
    
    return df_res

    