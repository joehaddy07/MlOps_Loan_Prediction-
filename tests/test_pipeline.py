from src.pipeline import LoanPipeline

class LoanDataVisualizer:
    """Composes BasePlot subclasses for loan dataset visualizations."""

    def __init__(self, plots=None):
        self.plots = plots if plots is not None else [
            CountPlot(),
            HistPlot(),
            BoxPlot(),
            RelationshipPlot(),
            CorrelationHeatmap(),
        ]

    def generate(self, df, output_dir=None):
        for plot in self.plots:
            if hasattr(plot, "plot"):
                plot.plot(df, output_dir=output_dir)
            elif hasattr(plot, "render"):
                plot.render(df, output_dir=output_dir)