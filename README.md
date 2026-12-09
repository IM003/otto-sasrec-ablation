# OTTO – Multi-Objective Recommender System : SASRec & Étude d'Ablation (Type + Temps)

Implémentation complète en PyTorch d'un système de recommandation séquentiel basé sur **SASRec** (*Self-Attentive Sequential Recommendation*) appliqué au dataset e-commerce [OTTO – Multi-Objective Recommender System](https://www.kaggle.com/competitions/otto-recommender-system), accompagnée d'une étude d'ablation contrôlée évaluant l'apport du **type d'événement** (`clicks`, `carts`, `orders`) et de l'**écart temporel** entre interactions.

---

## 1. Problématique & Hypothèse

Dans le e-commerce, les sessions utilisateurs sont composées d'une succession d'actions hétérogènes : des clics rapides d'exploration, des ajouts au panier et des commandes, espacés de quelques secondes à plusieurs jours.

- **Limitation de SASRec standard** : l'architecture originale n'encode que l'**identifiant de l'article** et sa **position** dans la séquence, ignorant la nature de l'action et le rythme temporel de la navigation.
- **Hypothèse testée** : enrichir l'entrée du Transformer causal avec un **embedding du type d'événement** et un **embedding d'écart de temps discrétisé (`Δt`)** permet au modèle de mieux capter l'intention d'achat et d'améliorer la prédiction du **prochain clic**, sans alourdir l'architecture.

---

## 2. Préparation des données & Protocole anti-fuite

Le dataset complet d'OTTO contient plus de 12 millions de sessions et 1,86 million d'articles en JSONL. Pour garantir une exécution reproductible et rapide sur **Google Colab (GPU T4, 15 Go VRAM)** :

1. **Conversion streaming JSONL → Parquet** : lecture séquentielle par blocs de **50 000 sessions** (`258` fichiers Parquet compressés en Snappy stockés sur Google Drive) afin de limiter l'empreinte RAM.
2. **Découpage temporel strict** :
   - **Entraînement (`331 349` séquences)** : sessions antérieures aux 7 derniers jours.
   - **Validation (`39 343` séquences)** : sessions actives dans les 7 derniers jours et contenant au moins un clic cible.
3. **Catalogue réduit (`150 000` articles)** : vocabulaire construit **exclusivement** à partir des fréquences d'articles du jeu d'entraînement (`vocab_size = 150 001` avec le token de padding `0`).
4. **Garantie zéro fuite de données** :
   - Aucune session de validation n'apparaît dans le jeu d'entraînement.
   - Pour chaque session de validation, la cible est son **dernier clic** dans la fenêtre de validation, et ce clic est **strictement exclu** de la séquence d'entrée.

---

## 3. Architecture & Variantes d'ablation

Toutes les variantes partagent exactement le même squelette Transformer causal (`max_len = 50`, `embed_dim = 64`, `2` blocs, `2` têtes d'attention, `dropout = 0.2`, activation `GELU`, normalisation `norm_first=True`) :

| Variante | Embeddings en entrée | Description |
| :--- | :--- | :--- |
| **Popularité (contrôle)** | — | Top-20 des articles les plus fréquents en Train (garde-fou anti-bug) |
| **SASRec_baseline** | `Article + Position` | Modèle séquentiel causal standard |
| **SASRec_+type** | `Article + Position + Type` | Ajoute un embedding pour `clicks` (0), `carts` (1), `orders` (2) |
| **SASRec_+time** | `Article + Position + Temps` | Ajoute un embedding de l'écart `Δt` discrétisé en 64 buckets (`floor(log2(Δt + 1)) + 1`) |
| **SASRec_+type+time** | `Article + Position + Type + Temps` | Combinaison complète des signaux comportementaux et temporels |

### Entraînement & Évaluation
- **Entraînement** : `CrossEntropyLoss(ignore_index=0)` sur le prochain article, optimiseur `AdamW` (`lr = 1e-3`, `weight_decay = 1e-4`), précision mixte (`AMP`), `batch_size = 128`, `3` époques sur GPU T4 (~140 s par époque, soit ~7 min par variante), graine fixe `SEED = 42`.
- **Évaluation sans échantillonnage** : classement exact sur l'ensemble du catalogue (`150 001` articles) via produit scalaire entre la représentation finale et la matrice d'embeddings d'articles, évalué par **Recall@20** et **MRR@20**.

---

## 4. Résultats de l'étude d'ablation

| Variante | Recall@20 | MRR@20 | Écart Recall@20 vs Baseline | Écart MRR@20 vs Baseline |
| :--- | :---: | :---: | :---: | :---: |
| Popularité (contrôle) | 0.01070 | 0.00244 | -0.25692 | -0.22066 |
| SASRec_baseline | 0.26762 | 0.22310 | — | — |
| SASRec_+type | 0.26696 | 0.22260 | -0.00066 | -0.00050 |
| SASRec_+time | 0.26650 | 0.22637 | -0.00112 | +0.00327 |
| **SASRec_+type+time** | **0.26922** | **0.22834** | **+0.00160** | **+0.00524** |



### Enseignements clés
1. **Validation du pipeline** : `SASRec_baseline` surpasse la baseline de popularité d'un facteur **25× en Recall@20** (`0.26762` vs `0.01070`) et **91× en MRR@20** (`0.22310` vs `0.00244`), confirmant l'absence de fuite ou de défaut d'apprentissage.
2. **Effet des signaux pris isolément** : l'ajout du type seul (`+type`) reste neutre sur les 3 époques, tandis que l'écart temporel seul (`+time`) améliore sensiblement la précision du classement (`MRR@20` passe de `0.22310` à `0.22637`).
3. **Synergie `+type+time`** : la combinaison des deux signaux obtient le meilleur score sur les **deux** métriques (`0.26922` en Recall@20 et `0.22834` en MRR@20), confirmant que le modèle exploite conjointement la nature de l'action et son rythme temporel.

---

## 5. Limites, comparabilité & perspectives

> **Note sur la comparabilité** : En raison du sous-échantillonnage et du catalogue limité aux `150 000` articles les plus fréquents (contraintes de quota GPU Colab T4), les valeurs absolues ci-dessus ne sont pas directement comparables aux scores du benchmark officiel sur le catalogue complet de 1,86M d'articles (`GRU4Rec+` 0.443, `SASRec` 0.307, `TRON` 0.472 en Recall@20). L'étude mesure rigoureusement l'apport relatif de chaque composant par rapport à notre propre baseline sur les mêmes données et la même graine.

### Pistes d'amélioration
- **Objectif multi-tâches** : étendre la fonction de perte pour prédire conjointement les ajouts au panier (`carts`) et les commandes (`orders`), en pondérant selon les poids de la compétition OTTO (`0.10 / 0.30 / 0.60`).
- **Passage à l'échelle** : remplacer la Cross-Entropy complète par du *sampled softmax* ou entraîner sur GPU plus large (A100) pour couvrir les 1,86M d'articles.
- **Capacité et durée** : augmenter `embed_dim` à `128` et entraîner sur davantage d'époques avec décroissance du taux d'apprentissage.

---

## 6. Structure du dépôt & Reproduction

- `README.md` : présentation complète du projet et des résultats.
- `requirements.txt` : dépendances Python (`torch`, `pandas`, `pyarrow`, `numpy`, `matplotlib`, `tqdm`).
- `notebooks/otto_sasrec_ablation.ipynb` : notebook Google Colab complet (téléchargement Kaggle, conversion Parquet, split anti-fuite, entraînement, ablation et graphiques).
- `results/ablation_results.csv` : tableau brut des métriques mesurées.
- `results/ablation_plot.png` : graphique comparatif généré par le notebook.
- `.gitignore` : exclusion des fichiers lourds (`*.parquet`, `*.jsonl`, `*.pt`) et des clés API (`kaggle.json`).

### Exécution rapide sur Google Colab
1. Importer `notebooks/otto_sasrec_ablation.ipynb` dans Google Colab et activer l'accélérateur **GPU T4**.
2. Renseigner votre jeton API Kaggle dans la cellule 2 (ou déposer `kaggle.json` sur Google Drive).
3. Exécuter les cellules dans l'ordre : les chunks Parquet et les checkpoints sont sauvegardés automatiquement sur Google Drive.
