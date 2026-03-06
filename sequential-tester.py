import numpy as np
import pandas as pd

class SequentialTester:
    '''
    implementating a class for sequential testing of the hypothesis of equality of means 
    for the case of a simple main hypothesis and a simple alternative hypothesis
    using the Wald test.
    '''
    def __init__(
        self, metric_name, time_column_name,
        alpha, beta, pdf_one, pdf_two
    ):
        """
        Creating a class to test the hypothesis of equality of means using the Wald test.

        It is assumed that the mean value of the metric for the distribution of the alternative hypothesis with density pdf_two is greater.

        :param metric_name: str, column with measurements.
        :param time_column_name: str, date and time of measurements.
        :param alpha: float, permissible first type error.
        :param beta: float, permissible second type error.
        :param pdf_one: function, distribution density function for H0.
        :param pdf_two: function, distribution density function for H1.
        """
        self.metric_name = metric_name
        self.time_column_name = time_column_name
        self.alpha = alpha
        self.beta = beta
        self.pdf_one = pdf_one
        self.pdf_two = pdf_two

        self.lower_bound = np.log(self.beta / (1 - self.alpha))
        self.upper_bound = np.log((1 - self.beta) / self.alpha)
        
        self.prev_z = 0
        self.current_length = 0
        self.result = None

    def _wald_test(self, control_values, pilot_values):
        '''
        Implementing the Wald test. 
        '''
        min_len = min([len(control_values), len(pilot_values)])

        delta_values = pilot_values - control_values
        
        pdf_control_values = self.pdf_one(delta_values)
        pdf_pilot_values = self.pdf_two(delta_values)
        
        z = self.prev_z + np.cumsum(np.log(pdf_pilot_values / pdf_control_values))
        self.prev_z = z[-1]

        indexes_lower = np.arange(min_len)[z < self.lower_bound]
        indexes_upper = np.arange(min_len)[z > self.upper_bound]
        first_index_lower = indexes_lower[0] if len(indexes_lower) > 0 else min_len + 1
        first_index_upper = indexes_upper[0] if len(indexes_upper) > 0 else min_len + 1

        if first_index_lower < first_index_upper:
            self.result = (0, self.current_length + first_index_lower + 1)
            return self.result
        elif first_index_lower > first_index_upper:
            self.result = (1, self.current_length + first_index_upper + 1)
            return self.result
        else:
            self.current_length += min_len
            return 0.5, self.current_length

    
    def run_test(self, data_control, data_pilot):
        """
        Runs a new test, testing the hypothesis of equality of means.
        
        :param data_control: pd.DataFrame, control group data.
        :param data_pilot: pd.DataFrame, pilot group data.
        
        :return (result, length):
            result: float,
                0 - reject H1,
                1 - reject H0,
                0.5 - there is not enough data to make a decision
            length: int, the amount of data required to make a decision. 
                         If there is insufficient data, it returns the current amount of data. 
                         The amount of data is the number of elements in one of the data_control or data_pilot sets. 
                         They are guaranteed to be equal.
        """
        control_values = data_control.sort_values(by=self.time_column_name)[self.metric_name].values
        pilot_values = data_pilot.sort_values(by=self.time_column_name)[self.metric_name].values
        
        self.result = None
        self.prev_z = 0
        self.current_length = 0

        return self._wald_test(control_values, pilot_values)
        
    
    def add_data(self, data_control, data_pilot):
        """
        Adding new data, testing the hypothesis of equality of means.
        
        It is guaranteed that the data is new and does not duplicate previously added data.
        
        :param data_control: pd.DataFrame, new control group data.
        :param data_pilot: pd.DataFrame, new pilot group data.
        
        :return (result, length):
            result: float,
                0 - reject H1,
                1 - reject H0,
                0.5 - there is not enough data to make a decision
            length: int, the amount of data required to make a decision. 
                         If there is insufficient data, it returns the current amount of data. 
                         The amount of data is the number of elements in one of the data_control or data_pilot sets. 
                         They are guaranteed to be equal.
        """
        control_values = data_control.sort_values(by=self.time_column_name)[self.metric_name].values
        pilot_values = data_pilot.sort_values(by=self.time_column_name)[self.metric_name].values
        
        if self.result:
            return self.result
        else:            
            return self._wald_test(control_values, pilot_values)