*The project was completed as part of the [HardML](https://karpov.courses/ml-hard) course by
[karpov.courses](https://karpov.courses/). The project, as well as the entire course, was
successfully completed with the highest grade
([certificate](https://lab.karpov.courses/certificate/d22be6be-aa1f-4f8a-a6f0-8dc4546b11de/en/)).*

# Advanced A/B-testing module
Some of the assignments completed as a part of "Advanced A/B-testing" module of [HardML](https://karpov.courses/ml-hard) course by [karpov.courses](https://karpov.courses/).


## Content
* ***ci-bernoulli.py*** implements the calculation of the confidence interval for the Bernoulli distributed variables.
* ***1st-type-error.py*** implements the estimation of the Type I error using the bootstrap method.
* ***2nd-type-error.py*** implements the estimation of the Type II error depending on the effect size using the bootstrap method.
* ***sales-metrics.py*** implements a function for calculating sales metrics such as total revenue, number of purchases,
average order value and average number of items per purchase.
* ***sample-size.py*** implements a function for estimating the amount of data required to find a given effect of a given metric.
* ***select_stratified_groups.py*** implements a CUPED metric transformation, i.e. calculating the pilot-time metrics, covariat, 
and the transformed cuped metric. 
* ***cuped-metric.py*** implements the CUPED method for variance reduction. 
The metric during the experiment, the covariate, and the cuped-transformed metric are calculated.
* ***linearization.py*** implements a function for calculating user's linearized metric.
* ***ab-splitter.py*** implements the division of users into experiments using the double hashing method.
* ***sequential-tester.py*** is an implementation of a class for sequential testing of the hypothesis of equality of means 
for the case of a simple main hypothesis and a simple alternative hypothesis using the Wald test.
* ***ab-service.py*** is the final project of the module, implementing the experiment evaluation service.
Project Summary: We have five weeks of user and purchase data. 
A series of experiments are being conducted during the sixth week. 
The goal is to increase average revenue per user. 
The service's goal is to determine whether this change is worth implementing.
