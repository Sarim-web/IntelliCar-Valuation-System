import matplotlib.pyplot as plt
import seaborn as sns


def plot_distribution(df, column):
    plt.figure()
    sns.histplot(df[column].dropna())
    plt.title(column)
    return plt
