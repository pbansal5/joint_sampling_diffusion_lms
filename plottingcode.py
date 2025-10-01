import matplotlib.pyplot as plt
import os 
import json 
from pprint import pprint 
import seaborn as sns
import pandas as pd
import numpy as np
# plt.rcParams['text.usetex'] = True
import matplotlib as mpl

# Your table data
def generate_plot_nll_mauve_good():

    joint_runtime, joint_nll, joint_mauve = [135.55, 207.46, 251.82, 296.19], [4.25, 4.99, 5.34, 5.580], [1.0, 0.96, 0.90, 0.87]
    marginal_runtime, marginal_nll, marginal_mauve = [135.55, 253.84, 327.91, 401.13], [4.25, 5.687, 6.149, 6.519], [1.0, 0.76, 0.48, 0.31]
    ebm_runtime, ebm_nll, ebm_mauve = [ 135.55, 253.84, 327.91, 401.13 ], [3.75, 5.26, 5.76, 6.18], [0.96, 0.83, 0.58, 0.39]


    sns.set_theme(style="ticks") # , rc={"font.family": "serif"}
    # plt.figure(figsize=(8, 6))

    fig, ax1 = plt.subplots(figsize=(8,4))

    # Left y-axis → NLL
    ax1.set_xlabel("Tokens/sec", fontweight='bold', fontsize=18)
    ax1.set_ylabel("MAUVE", fontweight='bold', fontsize=18)
    ax1.plot(marginal_runtime, marginal_mauve, "s:", color="salmon", label="Parallel", linewidth=3)
    # ax1.plot(ebm_runtime , ebm_nll, "^:", color="tab:blue", label="EBM NLL")
    ax1.plot(joint_runtime, joint_mauve, "o-", color="skyblue", label="ADJUST (ours)", linewidth=3)
    ax1.tick_params(axis="y")
    plt.yticks(fontsize=18)
    plt.xticks(fontsize=18)

    # # Right y-axis → Mauve
    # ax2 = ax1.twinx()
    # ax2.set_ylabel("MAUVE", color="salmon")
    # ax2.plot(marginal_runtime, marginal_mauve, "s:", color="salmon", label="Marginal MAUVE")
    # # ax2.plot(ebm_runtime , ebm_mauve, "^:", color="tab:red", label="EBM Mauve")
    # ax2.plot(joint_runtime, joint_mauve, "o-", color="salmon", label="Joint MAUVE")
    # ax2.tick_params(axis="y", labelcolor="salmon")
    # # plt.ylabel(label,fontsize=20,fontweight='bold')

    # Legends
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    # lines_2, labels_2 = ax2.get_legend_handles_labels()
    # lines = [[lines_1[i], lines_2[i]] for i in range(len(lines_1))]
    # labels = [[labels_1[i], labels_2[i]] for i in range(len(labels_1))]
    # lines = [x for lines_ in lines for x in lines_]
    # labels = [x for labels_ in labels for x in labels_]
    # ax1.legend(lines, labels, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4)
    ax1.legend(lines_1, labels_1, loc="best", fontsize=18)

    # Grid and layout
    ax1.grid(True, linestyle="--", alpha=0.6)
    fig.tight_layout()
    # plt.xlim(left=0)
    plt.savefig('figs/fig1.pdf')

def generate_hero():

    data_T1 = np.array([
    # Marginal
    [[4.25, 1.00], [5.68, 0.76], [6.14, 0.48], [6.52, 0.31]],
    # EBM
    [[3.75, 0.96], [5.26, 0.83], [5.76, 0.58], [6.18, 0.39]],
    # Joint (Ours)
    [[4.25, 1.00], [4.99, 0.96], [5.34, 0.90], [5.58, 0.87]]
    ])
    
    # Set up the plot
    sns.set_theme(style="ticks") # , rc={"font.family": "serif"}
    plt.figure(figsize=(8, 5))

    # Set bar width and spacing
    bar_width = 0.20
    x = np.arange(4)

    # Create two bar positions for each metric

    for id_,name_,label,ylim in [(0,'figs/fig4.pdf',"NLL",3),(1,'figs/fig5.pdf',"MAUVE",0.2)]:
        plt.bar(x - bar_width, data_T1[0,:,id_], width=bar_width, label="Parallel", color="salmon",    hatch="/")
        plt.bar(x , data_T1[1,:,id_], width=bar_width, label="EBM", color="mediumseagreen",   hatch="\\")
        plt.bar(x + bar_width, data_T1[2,:,id_], width=bar_width, label="ADJUST (ours)", color="skyblue",   hatch="x")

        # Format the plot
        plt.xticks(x, ['1',"2","3","4"], fontsize=18)
        # plt.xticks(fontsize=14)
        plt.yticks(fontsize=18)
        # plt.title("Generative NLL vs Tokens/Step")
        plt.ylabel(label,fontsize=20,fontweight='bold')
        plt.ylim(bottom=ylim)
        plt.grid(axis='y', linestyle="--", alpha=0.6)
        plt.xlabel("Tokens/Step",fontsize=18,fontweight='bold')
        if (id_ == 0):
            plt.legend(fontsize=18)
        plt.tight_layout()

        # Save and show the plot
        plt.savefig(name_)
        plt.clf()


def generate_plot_gsm_mbpp_good():

    marginal_gsm_timings = [19.88, 32.48, 41.87, 51.82]
    joint_gsm_timings = [19.88, 28.51, 35.60, 41.76]
    marginal_gsm_acc = [85.20, 76.80 , 67.60 ,58.00]
    joint_gsm_acc = [85.20 ,80.08 , 77.60, 74.00]
    
    sns.set_theme(style="ticks") # , rc={"font.family": "serif"}

    fig, ax1 = plt.subplots(figsize=(8,4))

    # Left y-axis → NLL
    ax1.set_xlabel("Tokens/sec", fontweight='bold', fontsize=18)
    ax1.set_ylabel("GSM8K", fontweight='bold', fontsize=18)
    ax1.plot(joint_gsm_timings, joint_gsm_acc, "o-", color="skyblue", label="ADJUST (ours)", linewidth=3)
    ax1.plot(marginal_gsm_timings, marginal_gsm_acc, "s:", color="salmon", label="Parallel", linewidth=3)
    # ax1.tick_params(axis="y", labelcolor="tab:blue")
    plt.yticks(fontsize=18)
    plt.xticks(fontsize=18)


    # Legends
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    # ax1.legend(lines_1 , labels_1 , loc="best")

    # Grid and layout
    ax1.grid(True, linestyle="--", alpha=0.6)
    fig.tight_layout()
    plt.savefig('figs/fig2.pdf')

def generate_plot_apd():
    marginal_toks = [1,2,3,4]
    marginal_acc = [39.20, 30.00, 30.00, 26.40]
    joint_toks = [1,2,3,4]
    joint_acc = [39.20, 37.20, 36.40, 32.80]
    apd_toks = [1, 2.31, 2.49, 2.67, 2.94, 3.56]
    apd_acc = [60.40, 41.60, 37.60, 24.80, 16.80, 10.00]
    
    sns.set_theme(style="ticks") # , rc={"font.family": "serif"}

    fig, ax1 = plt.subplots(figsize=(8,4))

    # Left y-axis → NLL
    ax1.set_xlabel("Tokens/step", fontweight='bold', fontsize=18)
    ax1.set_ylabel("GSM8K", fontweight='bold', fontsize=18)
    ax1.plot(joint_toks, joint_acc, "o-", color="skyblue", label="ADJUST (ours)", linewidth=3)
    ax1.plot(marginal_toks, marginal_acc, "s:", color="salmon", label="Parallel", linewidth=3)
    ax1.plot(apd_toks, apd_acc, "d--", color="mediumseagreen", label="APD", linewidth=3)

    plt.yticks(fontsize=18)
    plt.xticks(fontsize=18)

    # Legends
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    # ax1.legend(lines_1 , labels_1 , loc="best", fontsize=18)

    # Grid and layout
    ax1.grid(True, linestyle="--", alpha=0.6)
    fig.tight_layout()
    # plt.xlim(left=0)
    plt.savefig('figs/fig3.pdf')

def generate_plot_apd_nll():
    marginal_toks = [1,2,3,4]
    marginal_acc = [4.25,5.68 ,6.14,6.52]
    joint_toks = [1,2,3,4]
    joint_acc = [4.25,4.99 ,5.34,5.58 ]
    apd_toks = [1, 1.78, 2.37 ,4.13]
    apd_acc = [4.39, 5.71, 6.70, 7.74 ]

    sns.set_theme(style="ticks") # , rc={"font.family": "serif"}

    fig, ax1 = plt.subplots(figsize=(8,4))

    # Left y-axis → NLL
    ax1.set_xlabel("Tokens/step", fontweight='bold', fontsize=18)
    ax1.set_ylabel("NLL", fontweight='bold', fontsize=18)
    ax1.plot(joint_toks, joint_acc, "o-", color="skyblue", label="ADJUST (ours)", linewidth=3)
    ax1.plot(marginal_toks, marginal_acc, "s:", color="salmon", label="Parallel", linewidth=3)
    ax1.plot(apd_toks, apd_acc, "d--", color="mediumseagreen", label="APD", linewidth=3)

    plt.yticks(fontsize=18)
    plt.xticks(fontsize=18)

    # Legends
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    ax1.legend(lines_1 , labels_1 , loc="best", fontsize=18)

    # Grid and layout
    ax1.grid(True, linestyle="--", alpha=0.6)
    fig.tight_layout()
    # plt.xlim(left=0)
    plt.savefig('figs/fig6.pdf')


def get_nll_mauve_numbers():
    path = '/scratch/09883/parikshitb52/diffusion/eagle/lm_eval/09.06.082429/gen_ppl_eval/'
    dirs = [os.path.join(path, d) for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))]
    result_jsons = [os.path.join(d, 'results.json') for d in dirs if os.path.isfile(os.path.join(d, 'results.json'))]
    jsons = [json.load(open(file)) for file in result_jsons]
    temperature = 1.0
    use_marginals = True
    decoding_strategy = 'fixed'
    jsons_filtered = [d for d in jsons if (d['temperature'] == temperature and d['use_marginals'] == use_marginals and d['decoding_strategy'] == decoding_strategy)]
    keys_to_keep = ["val/gen_ppl_q7b", "mauve", "avg_tokens", "tokens_per_sec"]
    filtering_entries = lambda x : dict({k:v for k,v in x.items() if k in keys_to_keep})
    jsons_filtered = [filtering_entries(d) for d in jsons_filtered]
    pprint (jsons_filtered)

def get_gsm8k_mbpp_numbers():
    # path = '/scratch/09883/parikshitb52/diffusion/eagle/lm_eval/09.06.082429/lm_evals/'
    path = '/scratch/09883/parikshitb52/diffusion/eagle/lm_eval/09.17.090204/lm_evals/'
    dirs = [os.path.join(path, d) for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))]
    result_jsons = [os.path.join(d, 'results.json') for d in dirs if os.path.isfile(os.path.join(d, 'results.json'))]
    jsons = [json.load(open(file)) for file in result_jsons]

    use_marginals = False
    decoding_strategy = 'fixed'
    # task, task_sub = 'gsm8k_cot', 'exact_match,flexible-extract'
    task, task_sub = 'minerva_math', 'exact_match,none'
    # task, task_sub = 'mbpp', 'pass_at_1,none' 

    if use_marginals is None:
        jsons_filtered = [d for d in jsons if (d['decoding_strategy'] == decoding_strategy and (d['results'].get(task) is not None))]
    else :
        jsons_filtered = [d for d in jsons if (d['use_marginals'] == use_marginals and d['decoding_strategy'] == decoding_strategy and (d['results'].get(task) is not None))]

    for d in jsons_filtered:
        d.update({"acc":d['results'][task][task_sub]})
    
    # keys_to_keep = ["acc", "avg_tokens", "tokens_per_sec", 'use_marginals']
    keys_to_keep = ["acc", "avg_tokens", "adaptive_mixture", "diffusion_steps"]
    # keys_to_keep = ["avg_tokens", "tokens_per_sec", 'use_marginals']
    filtering_entries = lambda x : dict({k:v for k,v in x.items() if k in keys_to_keep})
    jsons_filtered = [filtering_entries(d) for d in jsons_filtered]
    for x in jsons_filtered:
        print ('& %0.2f & %0.2f '%(x['acc']*100, x['avg_tokens']))
    pprint (jsons_filtered)

    return 

if __name__ == "__main__": 
    # get_gsm8k_mbpp_numbers()
    generate_plot_gsm_mbpp_good()
    generate_plot_nll_mauve_good()
    generate_plot_apd()
    generate_plot_apd_nll()
    generate_hero()