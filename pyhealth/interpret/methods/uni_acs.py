"""Unified Auto Clinical Scoring for ML Models

This module attempts to implement the Unified Auto Clinical Scoring (Uni-ACS)
explainer for translating ML models to clinical scores. It utilizes SHAP 
values to create scoring values that can be utilied to predict the probability 
of the Y data

Paper:
    A. Li, M. L. Ong, C. W. Oei, W. Lian, H. P. Phua, L. H. Htet, W. Y. Lim, and M. Motani
    "Unified Auto Clinical Scoring (Uni-ACS) with InterpretableML models"
    PMLR Vol. 182:26–53, 2022
    https://proceedings.mlr.press/v182/li22a/li22a.pdf
"""
import numpy as np
import pandas as pd
from typing import Dict, Tuple

from scipy.speical import expit
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier

from pyhealth.models import BaseModel
from .base_interpreter import BaseInterpreter

import shap

class UniACS(BaseInterpreter):
    """
    Unified Auto Clinical Scoring for ML Models

    Converts SHAP values and expected value from a binary classifer model into a scoring
    table similar to clinincal scores. Points from the scores of features can be added
    together to create an over all score, and then input into the scoring table to produce
    the approximate probabilty of the classification to be true.

    Args:
        top_k (int): The number of features to be selected by the mean SHAP
        min_unit_threshold (float): The minimum the phi_unit can be for scaling the SHAP
            values into scores
        bins (int): The number of bins to be utilized by shap_to_phi

    Examples:
        >>> import numpy as np
        >>> import pandas as pd
        >>> from pyhealth.interpret.methods.uni-acs import UniACS
        >>> X = pd.DataFrame({
        ...     "age": [20, 30, 40, 50, 60],
        ...     "LOS": [18, 13, 17, 9, 19]
        ... })
        >>> shap_values = np.array([
        ...     [-0.2, -0.1, 0.1, 0.3, 0.4],
        ...     [0.5, 0.3, 0.4, -0.1, 0.5]
        ... ])
        >>> explainer = UniACS(top_k=10,min_unit_threshold=0.05,bins=20)
        >>> range = explainer.shap_to_phi(X, shap_values)
        >>> table = explainer.phi_to_scores(ranges)
        >>> probs = explainer.calculate_probabilites(table)

    """

    def __init__(
        self,
        top_k: int = 10,
        min_unit_threshold: float = 0.05,
        bins: int = 20,
        model: BaseModel = None,
    ):
        super().__init__(model)
        if top_k < 1:
            raise ValueError("top_k must be a value greater than 1")
        if min_unit_threshold < 0:
            raise ValueError("min_unit_threshold must be a non-negative value")
        if bins < 2:
            raise ValueError("bins must a value greater than 2")
        self.model = model
        self.top_k = top_k
        self.theshold = min_unit_threshold
        self.bins = bins

    def shap_from_data(
        self,
        X_train: pd.DataFrame,
        y_train: pd.DataFrame,
        params: dict,
        cv: int = 5,
    ) -> Tuple[np.ndarray, float]:
        """
        Compute SHAP Values from GradientBoostingClassifier

        This method uses the GradientBoostingClassifier from sklearn to fit the data, and 
        then calibrate the model according to the paper, and then running SHAP on each
        of the estimators and extracting their SHAP values and expected values then 
        averaging them

        Args:
            X_train (pd.DataFrame): X training data
            y_train (pd.DataFrame): y training data
            params {str: value}: Dictionary of parameters for GradientBoostingClassifier
            cv (int): The number of cross validation folds for calibrating GradientBoostingClassifier

        Returns:
            Tuple(nd.array[float], float): the average SHAP values in shape of X_train and the 
                expected value from the SHAP explainer
        """
        model = GradientBoostingClassifier(**params)
        model.fit(X_train, y_train)
        clf = CalibratedClassifierCV(model, cv=cv)
        clf.fit(X_train, y_train)
        shap_list = []
        expected_val_list = []
        for calibrated_clf in clf.calibrated_classifiers_:
            explainer = shap.TreeExplainer(calibrated_clf.estimator, model_output="raw")
            shap_val = explainer.shap_values(X_train)
            expected_val = explainer.expected_value
            shap_list.append(shap_val)
            expected_val_list.append(expected_val)
        shap_list = np.mean(shap_list, axis=0)
        expected_value_list = np.mean(expected_val_list, axis=0)
        expect_value = expected_value_list[0]

        return (shap_list, expect_value)

    def shap_to_phi(
        self,
        X: pd.DataFrame, 
        shap_values: np.ndarray, 
    ) -> pd.DataFrame:
        """
        Convert Shap Values to Phi values according to the paper

        This method smooths by quantile-bin averaging and linear interpolation of bin means.

        This smoother is an implementation choice. Average original signed SHAP
        values within each resulting interval. Intervals include their lower edge.
        
        Args:
            X (pd.Dataframe):  of the input data
            shap_values (np.ndarray): SHAP values from SHAP python library

        Returns: 
            pd.DataFrame[
                feature: str,
                lower: float,
                upper: float,
                n_train: int,
                mean_shap: float
            ]
        
        Raises:
            ValueError: if X and shap values do not have the same dimension
        """
        if X.empty or not X.columns.is_unique:
            raise ValueError("Provide nonempty, uniquely named features")
        if shap_values.shape != X.shape:
            raise ValueError("SHAP labels must match X on both axes.")
        phi = pd.DataFrame(
            shap_values,
            index=X.index,
            columns=X.columns,
        )
        phi = np.asarray(shap_values, dtype=float)
        top10 = phi.abs().mean().nlargest(10).index
        X = X[top10]
        phi = phi[top10]
        values = X.to_numpy(dtype=float)
        if phi.shape != values.shape or not np.isfinite(phi).all() or not np.isfinite(values).all():
            raise ValueError("X and SHAP must be aligned, finite 2-D numeric matrices.")

        records = []
        for j, feature in enumerate(X.columns):
            x, y = values[:, j], phi[:, j]
            unique = np.unique(x)
            groups = x if len(unique) <= self.bins else pd.qcut(x, self.bins, labels=False, duplicates="drop")
            centers = pd.DataFrame({"x": x, "y": y}).groupby(groups).mean()
            # Opposite signs bracketing an exact-zero plateau use its midpoint.
            nodes = centers.to_numpy()
            nonzero = np.flatnonzero(nodes[:, 1])
            cuts = []
            for left, right in zip(nonzero[:-1], nonzero[1:]):
                x0, y0 = nodes[left]
                x1, y1 = nodes[right]
                if np.sign(y0) == np.sign(y1):
                    continue
                if right == left + 1:
                    cut = x0 + (x1 - x0) * (-y0 / (y1 - y0))
                else:
                    cut = (nodes[left + 1, 0] + nodes[right - 1, 0]) / 2
                cuts.append(cut)
            bounds = [-np.inf, *cuts, np.inf]
            bins = np.searchsorted(cuts, x, side="right")
            for k, (lower, upper) in enumerate(zip(bounds, bounds[1:])):
                members = y[bins == k]
                records.append((feature, lower, upper, len(members), members.mean()))
        return pd.DataFrame(records, columns=["feature", "lower", "upper", "n_train", "mean_shap"])

    def phi_to_scores(
        self,
        ranges: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Converst Phi to readable score values

        This method converts phi by obtaining the aboslute value of the absolute minimum of 
        shape values(unit), thendividing all SHAP values by unit and rounding those values. 
        The scores are then subtracted by the minimum of the scores, to have the floor set
        to 0, then returned 

        Args:
            ranges (pd.Dataframe): The output from shap_to_phi
        
        Returns: 
            pd.DataFrame[
                feature: [str],
                lower: [float],
                upper: [float],
                n_train: [int],
                mean_shap: [float],
                points: [int]
            ]

        """
        table = ranges.copy()
        means = table["mean_shap"].to_numpy(dtype=float)
        if not means.size or not np.isfinite(means).all():
            raise ValueError("Expected finite category means.")
        magnitudes = np.abs(means[means != 0])
        # Exact zeros cannot be denominators. All-zero inputs yield zero points.
        unit = max(magnitudes.min(), self.threshold) if magnitudes.size else 1.0
        signed = [int(round(float(value / unit))) for value in means]
        self.unit = unit
        table["signed_points"] = signed
        minimum = min(signed)
        print(minimum)
        table["points"] = [value - minimum for value in signed]
        return table.groupby("feature").agg(list)

    def calculate_probabilites(
        self,
        table: pd.DataFrame,
        expected: float,
    ) -> Dict[int: float]:
        """
        Computes the probability of all possible scores

        This method computes the probability of all scores by summing all of the max scores
        in each category, and finding the absolute minimum across all features. Using 
        those values loop through every possible value between [min_score, max_score]
        and calculate the probability by using explit on the expected + score * phi_unit 
        (from previous step)

        Args:
            table (pd.Dataframe): The output from phi_to_scores
            expected (float): The expected value from SHAP explainer

        Returns:
            Dict[int: float]: Dictionary with the key being score and the value being 
                the probability from said score
        """
        max_score = 0
        min_score = np.inf
        for feature in table["points"]:
            max_score += max(feature)
            min_val = min(feature)
            if min_score > min_val:
                min_score = min_val
        prob_dict = {}
        for score in range(min_score, max_score+1):
            prob = expit((score)*self.unit + expected)
            prob_dict[score] = prob
        return prob_dict