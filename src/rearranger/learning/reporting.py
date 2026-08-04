import torch
import numpy as np
import matplotlib.pyplot as plt

def load_costs_and_phis(pt_path):
    data = torch.load(pt_path)
    costs, phis = [], []
    for item in data:
        costs.append(item[2])
        phis.append(item[3])
    phis = np.round(np.array(phis, dtype=float), 1)
    return np.array(costs, dtype=float), phis


def plot_stacked_hist(costs, phis):
    min_c = int(np.floor(costs.min()))
    max_c = int(np.ceil(costs.max()))

    step = 1
    bins = np.arange(min_c, max_c, step)
    centers = np.arange(min_c + (step/2), max_c, step)

    unique_phis = np.unique(phis)
    grouped_costs = [costs[phis == phi] for phi in unique_phis]
    colors = plt.get_cmap('Accent', len(unique_phis)).colors

    counts_matrix = np.array([np.histogram(gc, bins=bins)[0]
                             for gc in grouped_costs])
    totals = counts_matrix.sum(axis=0)

    _, ax = plt.subplots(figsize=(15, 7))

    ax.hist(
        grouped_costs,
        bins=bins,
        stacked=True,
        color=colors,
        edgecolor='black',
        label=[f"phi={phi:g}" for phi in unique_phis],
        rwidth=1.2
    )

    ax.set_xticks(bins)
    ax.set_xlabel('Cost')
    ax.set_ylabel('Count')

    ax.set_ylabel('Count')  # keep axis label
    ax.tick_params(axis='y', which='both', left=False,
                   right=False, labelleft=False)
    ax.set_title('Histogram of costs (stacked by phi)')
    ax.legend(title='phi', bbox_to_anchor=(1.02, 1), loc='upper left')
    ax.margins(y=0.2)

    y_offset = max(1, int(totals.max() * 0.03))
    for x, c in zip(centers, totals):
        ax.text(x, c + y_offset, str(int(c)),
                ha='center', va='bottom', fontsize=12)

    plt.tight_layout()
    plt.show()

def visiualize_dataset(data_path=None, phis_=None, costs_=None):
    costs, phis = None, None

    if data_path:
        costs, phis = load_costs_and_phis(data_path)
    elif phis_ and costs_:
        costs, phis = costs_, phis_
    else:
        raise Exception("you need data")
    
    plot_stacked_hist(costs, phis)
    

