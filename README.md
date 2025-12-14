```yaml
license: apache-2.0
```

# UncertaintyEstimator

> This is the public code repository for the paper "Uncertainty as A Label-Free Performance Estimator for Top-N Recommendation"

## Introduction
We investigates uncertainty as a label-free estimator of Top-N recommendation performance.
Based on the proposed probability-based **Li**st **D**istribution **u**ncertainty (**LiDu**), we conduct a matrix factorization experiment on synthethic dataset as well as five commonly used recommenders in six real-world recommendation datasets.
The theoritical motivation of LiDu is provided in *Theoritical motivation.pdf*.

![Empirical results suggest ranking performance of
recommenders is negatively correlated with our proposed
list distribution uncertainty across various datasets.](Figures/Illustration_figure.png)


## Matrix Factorization Experiment on a Synthetic Dataset
We test the Boltzmann hypothesis for prediction uncertainty on a matrix factorization (MF) experiment with ranking settings on a synthetic dataset.
This task resembles a recommendation task in which X and Y can represent user and item embeddings, respectively, and Z represents their interaction.
The MF task learns to reconstruct Z^\* by learning from a subset Z_{train} in Z^\*. 
Please refer to our paper for experimental results.
### Usage
```
cd Matrix_factorization
# run matrix factorization with N = 1000 and density = 4.0
python main.py --device 0 --N 1000 --density 4.0 --random_seed 45 --zipf_alpha 5 
```

## Performance Estimation on Real-world Recommendation Datasets

### Recommender training

We train five recommendation models on six different datasets for the performance estimation task.
Recommendation models include:

- **BPRMF**: A simple matrix factorization CF method with pair-wise BPR loss.
- **LightGCN**: A CF recommender with a simplified graph convolutional network over user-item interactions.
- **SimpleX**: A CF recommender that generates user profiles based on user IDs and historical interaction pooling, which optimizes through cosine contrastive loss (CCL).
- **SASRec**: A sequential recommender using a self-attention module to balance long-term and short-term prediction.
- **TiMiRec**: A sequential recommender to model users' multi-interest profiles and generate recommendations by distilled interest for the target item.

Datasets include:

- **Amazon**: Product review datasets from various categories on the Amazon platform. We choose two commonly-used subsets, Grocery and Gourmet Food (short as Grocery) and Beauty.
- **Movielens-1M**: A stable benchmark dataset with 1 million movie ratings.
- **Douban-Book**: A book rating dataset from Douban, a large website for book and music sharing.
- **XING**: A job recommendation dataset from RecSys Challenge 2017. We use it to recommend jobs for users based on user history.
- **Yelp**: A rating and review dataset for check-in interactions.

Detailed implementations of all models and datasets are shown in `Recommender_training`, where `Recommender_training/run.sh` includes all scripts to run the experiments.

### Performance Estimation

Our proposed uncertainty-based estimator, **LiDu**, is compared with the following baselines:

- **loss**: Average loss of interactions for a user in the training set when the model converges.
- **SMV**: A QPP method that predicts performance based on the deviation and magnitude of scores of Top-N items.
- **NQC**: A QPP method that uses the deviation of scores of Top-N items as an estimator of performance.
- **W-Graph**: A QPP method that builds a pruned graph based on the similarity of Top-N items and uses properties of the graph as estimators. All four weighted properties, WACC, WADC, WAND, and WD, are implemented. Due to space limitations, the best-performing method is reported as W-Graph.

Implementations of all QPP-based baselines are illustrated in `Performance_estimation/CalculateQpp.py`.
Implementations of **LiDu** and *loss*, as well as estimation results, are shown in `Performance_estimation/PerformanceEstimation.ipynb`.

### Further Analysis

In the paper, we discuss beyond-accuracy properties of **LiDu**, including its relation with users' interest dynamism and ranking list diversity.
Due to space limitation, the paper only shows the results with two models.
Here we display analysis results with all five models and six datasets.

<table>
<tr>
<td><img src="Figures/history_diversity.png" alt="Dynamism of User history" width="400"/></td>
<td><img src="Figures/rec_diversity.png" alt="Diversity of Recommendation" width="400"/></td>
</tr>
<tr>
<td align="center">Average LiDu-dp with different interest dynamism (training)</td>
<td align="center">Average LiDu-dp with different recommendation diversity (inference) </td>
</tr>
</table>

The figures indicate the same findings as we discussed in the paper:
1. Users with more dynamic interests tend to exhibit higher uncertainty as measured by LiDu.
2. When generating more diversified lists, recommenders exhibit higher uncertainty as measured by LiDu.

## Reference
Coming soon.
