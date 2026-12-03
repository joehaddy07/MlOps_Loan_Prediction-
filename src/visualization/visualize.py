from abc import ABC, abstractmethod

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

DEFAULT_FIGSIZE = (7, 4)       # one place to change the chart size


def is_numeric(series, max_categories=10):
    """True for real numbers. A 0/1 column like Credit_History has few distinct
    values, so it is treated as a category."""
    return pd.api.types.is_numeric_dtype(series) and series.nunique() > max_categories


# ============================================================
# 🔵 ABSTRACTION: every plot must be able to draw()
# ============================================================
class BasePlot(ABC):

    @abstractmethod
    def draw(self, df, *args, **kwargs):
        pass

    def _get_ax(self, ax, figsize=DEFAULT_FIGSIZE):
        # Written once here instead of in every subclass.
        return ax if ax is not None else plt.subplots(figsize=figsize)[1]


# ============================================================
# 🟢 INHERITANCE: each plot extends BasePlot
# ============================================================
class CountPlot(BasePlot):
    def draw(self, df, column, ax=None):
        ax = self._get_ax(ax)
        sns.countplot(data=df, x=column, ax=ax)
        ax.set_title(f"Count Plot: {column}")
        return ax


class HistPlot(BasePlot):
    def draw(self, df, column, ax=None):
        ax = self._get_ax(ax)
        sns.histplot(data=df, x=column, kde=True, ax=ax)      # kde=True: smooth line
        ax.set_title(f"Histogram: {column}")
        return ax


class BoxPlot(BasePlot):
    def draw(self, df, column, ax=None):
        ax = self._get_ax(ax)
        sns.boxplot(x=df[column], ax=ax)
        ax.set_title(f"Box Plot: {column}")
        return ax


class RelationshipPlot(BasePlot):
    def draw(self, df, feature, target, ax=None):
        ax = self._get_ax(ax)
        f_num = is_numeric(df[feature])
        t_num = is_numeric(df[target])

        if not f_num and not t_num:                       # category vs category
            sns.countplot(data=df, x=feature, hue=target, ax=ax)
            kind = "Count Plot"
        elif not f_num and t_num:                         # category vs number
            sns.boxplot(data=df, x=feature, y=target, ax=ax)
            kind = "Box Plot"
        elif f_num and not t_num:                         # number vs category
            sns.boxplot(data=df, x=target, y=feature, ax=ax)
            kind = "Box Plot"
        else:                                             # number vs number (was missing)
            sns.scatterplot(data=df, x=feature, y=target, ax=ax)
            kind = "Scatter Plot"

        ax.set_title(f"{feature} vs {target} ({kind})")
        return ax                                         # was missing: every plot returns ax


class CorrelationHeatmap(BasePlot):
    def draw(self, df, ax=None):
        numeric_df = df.select_dtypes(include="number")
        ax = self._get_ax(ax, figsize=(8, 6))
        sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm",
                    vmin=-1, vmax=1, ax=ax)               # fixed scale: colors mean the same every time
        ax.set_title("Correlation Heatmap")
        return ax


# ============================================================
# 🟣 ENCAPSULATION + 🟡 COMPOSITION: the class pipeline.py imports
# ============================================================
class LoanDataVisualizer:
    def __init__(self, df):
        self._df = df.copy()                  # private copy of the data

        # Composition: the visualizer HAS these five plot objects.
        self._count = CountPlot()
        self._hist = HistPlot()
        self._box = BoxPlot()
        self._relationship = RelationshipPlot()
        self._heatmap = CorrelationHeatmap()

    # 🔴 Same style for every plot; each call is delegated to a plot object.
    def count_plot(self, column, ax=None):
        return self._count.draw(self._df, column, ax=ax)

    def hist_plot(self, column, ax=None):
        return self._hist.draw(self._df, column, ax=ax)

    def box_plot(self, column, ax=None):
        return self._box.draw(self._df, column, ax=ax)

    def relationship_plot(self, feature, target, ax=None):
        return self._relationship.draw(self._df, feature, target, ax=ax)

    def correlation_heatmap(self, ax=None):
        return self._heatmap.draw(self._df, ax=ax)