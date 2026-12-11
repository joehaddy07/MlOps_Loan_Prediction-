from abc import ABC, abstractmethod

import matplotlib
matplotlib.use("Agg")                # save images only; never open a window
import matplotlib.pyplot as plt      # must still be imported after the line above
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
# LOAN DATA VISUALIZER
# ============================================================

class LoanDataVisualizer:

    def __init__(self, df=None, artifact_manager=None):

        # 🟣 Encapsulation
        # Keep the DataFrame and artifact manager as internal attributes.
        self.__df = df.copy() if df is not None else None
        self.__artifact_manager = artifact_manager

        # 🟡 Composition
        # LoanDataVisualizer contains instances of the plotting classes.
        self.__count = CountPlot()
        self.__hist = HistPlot()
        self.__box = BoxPlot()
        self.__relationship = RelationshipPlot()
        self.__heatmap = CorrelationHeatmap()

    def count_plot(self, column, ax=None):
        return self.__count.draw(self.__df, column, ax=ax)

    def hist_plot(self, column, ax=None):
        return self.__hist.draw(self.__df, column, ax=ax)

    def box_plot(self, column, ax=None):
        return self.__box.draw(self.__df, column, ax=ax)

    def relationship_plot(self, feature, target, ax=None):
        return self.__relationship.draw(
            self.__df, feature, target, ax=ax
        )

    def correlation_heatmap(self, ax=None):
        return self.__heatmap.draw(self.__df, ax=ax)

    def create_plots(self, data=None, target_col=None):

        # Work on a copy instead of changing the original DataFrame.
        self.__df = data.copy() if data is not None else self.__df

        if self.__df is None:
            raise ValueError("No DataFrame was provided.")

        saved_plots = []

        # Identify categorical and numerical columns.
        categorical_columns = self.__df.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()

        numerical_columns = self.__df.select_dtypes(
            include="number"
        ).columns.tolist()

        # Create count plots for categorical columns.
        for column in categorical_columns:
            if column != target_col:
                ax = self.count_plot(column)
                figure = ax.figure

                if self.__artifact_manager:
                    path = self.__artifact_manager.save_plot(
                        figure,
                        f"{column.lower()}_count_plot.png"
                    )
                    saved_plots.append(path)
                else:
                    plt.close(figure)

        # Create histograms and box plots for numerical columns.
        for column in numerical_columns:
            ax = self.hist_plot(column)
            figure = ax.figure

            if self.__artifact_manager:
                path = self.__artifact_manager.save_plot(
                    figure,
                    f"{column.lower()}_hist_plot.png"
                )
                saved_plots.append(path)
            else:
                plt.close(figure)

            ax = self.box_plot(column)
            figure = ax.figure

            if self.__artifact_manager:
                path = self.__artifact_manager.save_plot(
                    figure,
                    f"{column.lower()}_box_plot.png"
                )
                saved_plots.append(path)
            else:
                plt.close(figure)

        # Compare each feature against the target column.
        if target_col and target_col in self.__df.columns:

            feature_columns = [
                column for column in self.__df.columns
                if column != target_col
            ]

            for feature in feature_columns:
                ax = self.relationship_plot(feature, target_col)
                figure = ax.figure

                if self.__artifact_manager:
                    path = self.__artifact_manager.save_plot(
                        figure,
                        f"{feature.lower()}_vs_{target_col.lower()}.png"
                    )
                    saved_plots.append(path)
                else:
                    plt.close(figure)

        # Create correlation heatmap.
        if numerical_columns:
            ax = self.correlation_heatmap()
            figure = ax.figure

            if self.__artifact_manager:
                path = self.__artifact_manager.save_plot(
                    figure,
                    "correlation_heatmap.png"
                )
                saved_plots.append(path)
            else:
                plt.close(figure)

        return saved_plots
