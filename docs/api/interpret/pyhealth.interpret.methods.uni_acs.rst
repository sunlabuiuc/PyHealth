pyhealth.interpret.methods.uni_acs
=============================================

Overview
--------

Uni-ACS provides a way to translate machine learning models for classification 
problems into more human readable foramt. By utilizing SHAP, it can get the SHAP
values and expected value from the algorithm to obtain breakpoints in the features.
Within these breakpoints, obtain the mean shap values and scaling them by the 
smallest absolute value (unit), and the using the lowest as a floor, a scoring 
system can be made. Then probability of the classification being true can be obtain
by taking the logistic sigmoid of sum of the score times unit and expected value. 

The implementation follows the paper by Li A., et al (2022): "Unified Auto 
Clinical Scoring (Uni-ACS) with InterpretableML models" (https://proceedings.mlr.press/v182/li22a/li22a.pdf)

API Reference
-------------
.. autoclasss:: pyhealth.interpret.methods.uni_acs
    :members:
    :undoc-members:
    :show-inheritance:
    :member-order: bysource