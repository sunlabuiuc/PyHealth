"""Unified Auto Clinical Scoring for ML Models

This module attempts to implement the Unified Auto Clinical Scoring (Uni-ACS)
explainer for translating ML models to clinical scores. It utilizes SHAP 
values to create scoring values that can be utilied to predict the probability 
of the Y data

Paper:
    A. Li, M. L. Ong, C. W. Oei, W. Lian, H. P. Phua, L. H. Htet, W. Y. Lim, and M. Motani
    "Unified Auto Clinical Scoring (Uni-ACS) with InterpretableML models"
    PMLR Vol. 182:26-53, 2022
    https://proceedings.mlr.press/v182/li22a/li22a.pdf
"""
import numpy as np
import pandas as pd
from typing import Dict, Tuple

from scipy.special import expit
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier

from pyhealth.models import BaseModel


class UniACS():
    """
    Unified Auto Clinical Scoring for ML Models

    Converts SHAP values and expected value from a binary classifer model into a scoring
    table similar to clinincal scores. Points from the scores of features can be added
    together to create an over all score, and then input into the scoring table to produce
    the approximate probabilty of the classification to be true.

    shap_from_data refers to Steps 1-2 in the paper
    shap_to_phi refers to Steps 3-4i in the paper
    phi_to_scores refers to Step 4ii in the paper
    score_patients and calculate_probabilites refers to step 5 in the paper


    Args:
        top_k (int): The number of features to be selected by the mean SHAP
        min_unit_threshold (float): The minimum the phi_unit can be for scaling the SHAP
            values into scores
        bins (int): The number of bins to be utilized by shap_to_phi

    Examples:
        >>> from pyhealth.interpret.methods.uni_acs import UniACS
        >>> explainer = UniACS()
        >>> effects, baseline = explainer.shap_from_data(X_train, y_train, params)
        >>> ranges = explainer.shap_to_phi(X_train, effects)
        >>> table = explainer.phi_to_scores(ranges)
        >>> totals = explainer.score_patients(X_test, table)
        >>> risks = totals.map(explainer.calculate_probabilites(table, baseline))

    """

    def __init__(
        self,
        top_k: int = 10,
        min_unit_threshold: float = 0.05,
        bins: int = 20,
    ):
        if top_k < 1:
            raise ValueError("top_k must be a value greater than 1")
        if min_unit_threshold < 0:
            raise ValueError("min_unit_threshold must be a non-negative value")
        if bins < 2:
            raise ValueError("bins must a value greater than 2")
        self.top_k = top_k
        self.threshold = min_unit_threshold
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
        import shap

        model = GradientBoostingClassifier(**params)
        clf = CalibratedClassifierCV(model, cv=cv)
        clf.fit(X_train, y_train)
        shap_list = []
        expected_val_list = []
        for calibrated_clf in clf.calibrated_classifiers_:
            explainer = shap.TreeExplainer(
                calibrated_clf.estimator, model_output="raw")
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
        selected = phi.abs().mean().nlargest(self.top_k).index
        X = X.loc[:, selected]
        phi = phi.loc[:, selected].to_numpy(dtype=float)
        values = X.to_numpy(dtype=float)
        if phi.shape != values.shape or not np.isfinite(phi).all() or not np.isfinite(values).all():
            raise ValueError(
                "X and SHAP must be aligned, finite 2-D numeric matrices.")

        records = []
        for j, feature in enumerate(X.columns):
            x, y = values[:, j], phi[:, j]
            unique = np.unique(x)
            groups = x if len(unique) <= self.bins else pd.qcut(
                x, self.bins, labels=False, duplicates="drop")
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
            bins = np.searchsorted(cuts, x, side="right")
            occupied = np.unique(bins)

            # Extend the preceding occupied range across any empty bins.
            lower = -np.inf
            for i, k in enumerate(occupied):
                if i + 1 < len(occupied):
                    upper = cuts[occupied[i + 1] - 1]
                else:
                    upper = np.inf

                members = y[bins == k]
                records.append(
                    (feature, lower, upper, len(members), members.mean()))
                lower = upper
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
        unit = max(magnitudes.min(),
                   self.threshold) if magnitudes.size else 1.0
        signed = [int(round(float(value / unit))) for value in means]
        self.unit = unit
        table["signed_points"] = signed
        minimum = min(signed)
        table["points"] = [value - minimum for value in signed]
        return table.groupby("feature").agg(list)

    def score_patients(
        self,
        X: pd.DataFrame,
        table: pd.DataFrame,
        *,
        feature_names=None,
        imputer=None
    ) -> pd.Series:
        """
        Score a feature DataFrame or an iterable of PyHealth patient samples.

        Args:
            X (pd.DataFrame): Named features or samples with patient_id and a 1-D features vector.
            table (pd.DataFrame): Fitted category points, grouped by feature or one row per range.
            feature_names (array-like): Full vector order from the task, required for samples.
            imputer: Optional training-fitted transformer for raw features. Omit
                for previously imputed inputs.

        Returns:
            Panda Series of integer totals indexed in the original patient order.
        """
        if not isinstance(X, pd.DataFrame):
            if feature_names is None:
                raise ValueError(
                    "Supply the task's full feature_names for samples.")
            names = pd.Index(feature_names)
            ids, vectors = [], []
            for sample in X:
                vector = sample["features"]
                if hasattr(vector, "detach"):
                    vector = vector.detach().cpu().numpy()
                vector = np.asarray(vector, dtype=float)
                if vector.shape != (len(names),):
                    raise ValueError("Sample width must match feature_names.")
                ids.append(sample["patient_id"])
                vectors.append(vector)
            X = pd.DataFrame(vectors, columns=names, index=ids)
        if not X.columns.is_unique:
            raise ValueError("Feature names must be unique.")
        if imputer is not None and len(X):
            columns = getattr(imputer, "feature_names_in_", X.columns)
            transformed = imputer.transform(X.loc[:, columns])
            X = pd.DataFrame(np.asarray(transformed), index=X.index,
                             columns=imputer.get_feature_names_out(columns))
        totals = pd.Series(0, index=X.index, name="uniacs_score")
        if "feature" not in table.columns:
            table = table[["lower", "points"]].explode(
                ["lower", "points"]).reset_index()
        for feature, rows in table.groupby("feature", sort=False):
            x = X[feature].to_numpy(dtype=float)
            if not np.isfinite(x).all():
                raise ValueError(f"Impute {feature} before scoring.")
            rows = rows.sort_values("lower")
            bins = np.searchsorted(rows["lower"].to_numpy()[
                                   1:], x, side="right")
            totals = totals + rows["points"].to_numpy(dtype=int)[bins]
        return totals

    def calculate_probabilites(
        self,
        table: pd.DataFrame,
        expected: float,
    ) -> Dict[int, float]:
        """
        Computes the probability of scores in table

        Map each total to an approximate raw-model probability using the
        signed point total and SHAP baseline. Fold calibration is not applied.

        Args:
            table (pd.Dataframe): The output from phi_to_scores
            expected (float): The expected value from SHAP explainer

        Returns:
            Dict[int, float]: Dictionary with the key being score and the 
                value being the probability from said score
        """
        min_score = sum(min(points) for points in table["points"])
        max_score = sum(max(points) for points in table["points"])
        # Undo the global offset once for every scored feature.
        shift = sum(points[0] - signed[0] for points, signed in
                    zip(table["points"], table["signed_points"]))
        risks = {total: expit(expected + (total - shift) * self.unit)
                 for total in range(min_score, max_score + 1)}

        return risks

    def calculate_odds_ratio(
        self,
        table: pd.DataFrame
    ):
        """
        Computes the odds ratio for each of the features

        For each features find the min SHAP value, and subract all of the
        SHAP values by their respective min SHAP. Then raise e to the
        power of that value

        Args:
            table (pd.Dataframe): The output from phi_to_scores

        Returns:
            List[Tuple(str, int): The interval and the odds ratio of the threshold
        """
        output_list = []
        for variable in table.index.tolist():
            shap_list = table.loc[variable]["mean_shap"]
            min_shap = np.min(shap_list)
            ind = 0
            for shap in shap_list:
                if ind == 0:
                    output = f"{variable}<={round(table.loc[variable]["upper"][ind+1], 3)}"
                elif ind+1 < len(shap_list):
                    output = f"{round(table.loc[variable]["lower"][ind], 3)}<{variable}<={round(table.loc[variable]["upper"][ind+1], 3)}"
                else:
                    output = f"{variable}>{round(table.loc[variable]["lower"][ind], 3)}"
                output_list.append(
                    (output, float(round(np.exp(shap-min_shap), 3))))
                ind += 1
        return output_list
