# OTTO Multi-Objective Recommender System — SASRec & Ablation

Prédiction du prochain clic en session sur le dataset [OTTO – Multi-Objective Recommender System](https://www.kaggle.com/competitions/otto-recommender-system) avec PyTorch (**SASRec**), accompagnée d'une étude d'ablation mesurant l'apport du **type d'événement** (`clicks`, `carts`, `orders`) et de l'**écart temporel** (`log2 Δt`).

## Architecture & Protocole
- **Modèle de base (`SASRec_baseline`)** : Transformer causal (`embed_dim=64`, `2` blocs, `2` têtes, `max_len=50`) sur embeddings Article + Position, entraîné en Cross-Entropy sur 3 époques (`SEED=42`).
- **Amélioration proposée** :
  - `+type` : ajout d'un embedding du type d'événement (`click`, `cart`, `order`).
  - `+time` : ajout d'un embedding de l'écart de temps entre événements consécutifs discrétisé en `64` buckets logarithmiques (`floor(log2(Δt + 1))`).
  - `+type+time` : combinaison des deux signaux.
- **Préparation anti-fuite** :
  - **331 349** séquences d'entraînement (premières semaines) et **39 343** séquences de validation (7 derniers jours), avec sessions strictement disjointes.
  - Vocabulaire de **150 000** articles calculé uniquement sur Train (`vocab_size = 150 001`).
  - Cible en validation = dernier clic dans la fenêtre de validation, strictement exclu des entrées du modèle.
- **Évaluation** : classement complet sur l'ensemble des 150 000 articles (aucun échantillonnage de candidats), mesuré par `Recall@20` et `MRR@20`.

> **Note sur la comparabilité** : En raison du sous-échantillonnage et du catalogue réduit à 150 000 articles (contraintes GPU T4), ces métriques ne sont pas comparables au leaderboard officiel sur le dataset complet (1,8M articles : GRU4Rec+ `0.443`, SASRec `0.307`, TRON `0.472` en Recall@20). Chaque variante est évaluée par rapport à notre propre baseline sur les mêmes données et la même graine.

## Résultats de l'ablation

| Variante | Recall@20 | MRR@20 |
| :--- | :---: | :---: |
| Popularité (contrôle) | 0.01070 | 0.00244 |
| SASRec Baseline | 0.26762 | 0.22310 |
| SASRec + Type | 0.26696 | 0.22260 |
| SASRec + Temps | 0.26650 | 0.22637 |
| **SASRec + Type + Temps** | **0.26922** | **0.22834** |

- **Contrôle** : SASRec surpasse largement la baseline de popularité (`×25` en Recall@20).
- **Apport de l'ablation** : Pris isolément, `+type` et `+time` ont un effet neutre à légèrement positif sur `MRR@20` (`+0.0033` pour `+time`), mais leur combinaison **`+type+time`** obtient les meilleurs scores sur les deux métriques (`0.26922` en Recall@20 et `0.22834` en MRR@20, soit `+0.0052` en MRR@20 par rapport à la baseline).

![Ablation Plot](results/ablation_plot.png)

## Structure du dépôt
```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── otto_sasrec_ablation.ipynb
└── results/
    ├── ablation_results.csv
    └── ablation_plot.png
```
