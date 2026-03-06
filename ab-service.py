import os
import json

import numpy as np
import pandas as pd
from scipy import stats
from flask import Flask, jsonify, request

from catboost import CatBoostRegressor

'''
The final project of the "Advanced A/B-testing" module implements the experiment evaluation service.

Project Summary: 
    We have five weeks of user and purchase data. 
    A series of experiments are being conducted during the sixth week. 
    The goal is to increase average revenue per user. 
    The service's goal is to determine whether this change is worth implementing.
'''

ALPHA = 0.05

# obtaining purchase data
df_sales = pd.read_csv(os.environ['PATH_DF_SALES'])
# data preprocessing

class ProcessSales: 
    '''
    The class implements the preparation of sales data and calculating the values for the ttest.

    Init params: 
    :alpha: test significance level 
    :df: histirical sales data
    :metric: column name in the dataframe with metric values 
    :test_first_day: the first day of experiment
    :process_days: bool flag to calculate additional user features from the day value
    :calc_cuped: bool flag to apply CUPED method for data variance reduction 
    :min_metric_value: min allowed value of values (metic)
    :cov_pred_func: name of function (method) for calculating the regressor used in CUPED
    :catboost_train_features: features for training Catboost model
    '''
    def __init__(self, alpha: float = ALPHA, 
                 df: pd.DataFrame = df_sales, 
                 metric: str = 'cost', 
                 test_first_day: int = 36, 
                 process_days: bool = True, 
                 calc_cuped: bool = True, 
                 min_metric_value: float = 0,
                 cov_pred_func: str = 'user_mean', 
                 catboost_train_features: list[str] = ['channel', 'weekday', 'living_days'],
                 **kwargs
                 ): 
        self.alpha = alpha
        self.raw_df = df
        self.metric = metric
        self.cuped = calc_cuped
        self.tfd = test_first_day
        self.min_metric_value = min_metric_value
        self.catboost_train_features = catboost_train_features
        self.pred_func_sign = cov_pred_func
        self.cat_model = None

        self.df = self._prepare_data(process_days = process_days, calc_cuped = calc_cuped, **kwargs)

    def _preparation_scheme(self, func_sign):
        '''
        Returns a function along with its arguments to create a regressor
        '''
        schemes = dict(
            user_mean = {
                'func': self._user_mean, 
                'kwargs':{'fillna_method': 'mean'}
            },
            user_global_mean = {
                'func': self._user_mean, 
                'kwargs':{'fillna_method': 'global_mean'},
            },
            channel_mean = {
                'func' : self._channel_mean,
                'kwargs' : {},
            },
            catboost_model = {
                'func': self._catboost_model,
                'kwargs':{}
            },
            user_mean_channel_fillna =  {
                'func': self._user_mean, 
                'kwargs':{'fillna_method': self._channel_mean},
            },
            user_mean_catboost_fillna = {
                'func': self._user_mean,
                'kwargs': {'fillna_method': self._catboost_model}
            }
        )
        if func_sign in list(schemes.keys()):
            return schemes[func_sign]
        else:
            raise ValueError(f'"{func_sign}" is invalid data preparation format. Please use one option from the list: {list(schemes.keys())}')
        

    def _prepare_data(self, process_days, calc_cuped, **kwargs): 
        '''
        Preparing historical data for AB-testing
        '''
        global is_data_ready
        df_ = self.raw_df.copy()
        if process_days:
            df_ = self._process_days(df_)
        if calc_cuped:
            function_sheme = self._preparation_scheme(self.pred_func_sign)
            func_name   = function_sheme['func']
            func_kwargs = function_sheme['kwargs']
            df_ = self._calc_cuped(df_, func_name, **func_kwargs, **kwargs)
        is_data_ready = True
        return df_ 

    def _process_days(self, df): 
        '''
        Creating new user features based on day values: [weekday, first_day, living_days]
        '''
        df_ = df.copy()
        df_['weekday'] = df_.day % 7
        df_.replace({'weekday': 0}, 7, inplace=True)
        df_ = df_.merge(df_.groupby('user_id').agg(first_day=('day','min')), on='user_id', how='left')
        df_['living_days'] = df_.day - df_.first_day
        return df_

    def _calc_theta(self, y, y_cov):
        '''
        Calculating the theta coefficient for CUPED applying
        '''
        covariance = np.cov(y_cov, y)[0, 1]
        variance = y_cov.var()
        theta = covariance / variance
        return theta

    def _channel_mean(self, df, **kwargs):
        '''
        Calculating metric average value for each channel 
        '''
        predict_name = f'{self.metric}__channel_mean'
        train_df = df.loc[(df.day < self.tfd) & (df[self.metric] > self.min_metric_value)]
    
        mean_by_channel = train_df.groupby('channel').agg(channel_mean = ('cost','mean'))
        df_ = df.merge(mean_by_channel, on='channel', how='left').rename(columns={'channel_mean':predict_name})
        return df_
        
    def _catboost_model(self, df, **kwargs):
        '''
        Training catboost model to use the prediction as regressor
        '''
        predict_name = f'{self.metric}__catboost_model'
        train_df = df.loc[(df.day < self.tfd) & (df[self.metric] > self.min_metric_value)]
        model = CatBoostRegressor(**kwargs)
        X = train_df[self.catboost_train_features]
        y = train_df[self.metric]
        model.fit(X, y, verbose=False)
        self.cat_model = model

        df_ = df.copy()
        df_[predict_name] = model.predict(df_[self.catboost_train_features])
        return df_

    def _user_mean(self, df, fillna_method, **kwargs): 
        '''
        Calculating average metric value for each user and fill in NaN values according to the specified scenario.
        '''
        predict_name = f'{self.metric}__user_mean'
        train_df = df.loc[(df.day < self.tfd) & (df[self.metric] > self.min_metric_value)]
        
        mean_by_user = train_df.groupby('user_id').agg(user_mean = ('cost','mean'))
        df_ = df.merge(mean_by_user, on = 'user_id', how='left')

        if callable(fillna_method):
            col_name = f'{self.metric}_{fillna_method.__name__}'            
            df_[col_name] = fillna_method(df_, **kwargs)[col_name]
            df_[predict_name] = df_.user_mean.fillna(df_[col_name])            
        elif fillna_method in ['mean', 'global_mean', None]:
            mean_val = train_df[self.metric].mean()
            df_[predict_name] = df_.user_mean.fillna(mean_val)            
        elif isinstance(fillna_method, (int, float)) and not isinstance(fillna_method, bool):
            df_[predict_name] = df_.user_mean.fillna(fillna_method)            
        else:
            df_[predict_name] = df_.user_mean
            
        return df_


    def _calc_cuped(self, df, predict_func, **kwargs): 
        '''
        Applying CUPED method to the metric values
        '''
        y = self.metric
        y_cov = f'{self.metric}_{predict_func.__name__}'
        
        df_ = predict_func(df, **kwargs)
        df_[f'{y}_cuped'] = df_[y] - self._calc_theta(df_[y], df_[y_cov]) * df_[y_cov]
        
        return df_

            
    def get_metric(self, user_ids):
        '''
        Preparing final values for the ttest
        '''
        metric = f'{self.metric}_cuped' if self.cuped else self.metric
       
        users_mask = self.df.user_id.isin(user_ids)
        time_mask = self.df.day >= self.tfd
        test_ser =(
            self.df
            .loc[users_mask & time_mask]
            .groupby('user_id')[metric]
            .sum()            
        ) 
        return test_ser.values

        

    
is_data_ready = False


app = Flask(__name__)

process = ProcessSales(test_first_day = 36,                 
                       process_days = False, 
                       calc_cuped = True, 
                       min_metric_value = 0,
                       cov_pred_func = 'user_mean_channel_fillna', 
                       catboost_train_features = ['channel', 'weekday', 'living_days'],
                       iterations=200, 
                       learning_rate=0.01
                      )

def check_test(a, b):
    """
    Testing the hypothesis
    
    :param a: control group ids пользователей контрольной группы
    :param b: experimental group ids 
    :return: 1 - deploying changes, 0 - skipping changes.
    """
    metrics_a = process.get_metric(a)
    metrics_b = process.get_metric(b)
    pvalue = stats.ttest_ind(metrics_a, metrics_b).pvalue
    return int(pvalue < ALPHA) * int(metrics_b.mean() > metrics_a.mean())


@app.route('/ping')
def api_ping():
    global is_data_ready
    if is_data_ready: 
        return jsonify(status='ok')


@app.route('/check_test', methods=['POST'])
def api_check_test():
    test = json.loads(request.get_json())['test']
    has_effect = check_test(test['a'], test['b'])
    return jsonify(has_effect=has_effect)
