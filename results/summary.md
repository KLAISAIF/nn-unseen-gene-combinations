# Results

## All experiments

| experiment                        | model                      | dataset   | task                 | split                    | metric                        |   value |    chance |   minutes |
|:----------------------------------|:---------------------------|:----------|:---------------------|:-------------------------|:------------------------------|--------:|----------:|----------:|
| yam_1_pca_logreg_age_random       | 1_PCA_LogReg               | yamanaka  | age                  | random                   | balanced_accuracy             |  0.9772 | nan       |      0.01 |
| yam_2_mlp_age_random              | 2_MLP                      | yamanaka  | age                  | random                   | balanced_accuracy             |  0.9904 | nan       |      1.46 |
| yam_2_mlp_age_grouped             | 2_MLP                      | yamanaka  | age                  | leave_one_experiment_out | balanced_accuracy             |  0.6552 | nan       |     10.98 |
| yam_2_mlp_combination             | 2_MLP                      | yamanaka  | combination_16class  | random                   | balanced_accuracy             |  0.1148 |   0.0625  |      1.38 |
| yam_3_vae                         | 3_VAE                      | yamanaka  | reconstruction       | random                   | explained_variance            |  0.8252 | nan       |     11.87 |
| yam_4_cvae                        | 4_CVAE_NB                  | yamanaka  | reconstruction       | random                   | explained_variance            |  0.8311 | nan       |     12.12 |
| yam_4_cvae_heldout_combination    | 4_CVAE_NB                  | yamanaka  | held_out_combination | leave_combinations_out   | pearson_r_mean_shift          |  0.0741 | nan       |     12.95 |
| yam_5_cvae_adversarial            | 5_CVAE_adversarial         | yamanaka  | batch_removal        | random                   | batch_probe_balanced_accuracy |  0.8168 |   0.1667  |     17.12 |
| yam_5_batch_correction_controlled | 5_CVAE_batch_aware_decoder | yamanaka  | batch_removal        | controlled_150_epochs    | batch_probe_balanced_accuracy |  0.452  | nan       |      6.2  |
| nor_1_pca_logreg_perturbation     | 1_PCA_LogReg               | norman    | perturbation         | random                   | balanced_accuracy             |  0.2487 |   0.00422 |      0.88 |
| nor_2_mlp_perturbation            | 2_MLP                      | norman    | perturbation         | random                   | balanced_accuracy             |  0.3135 |   0.00422 |      4.09 |
| nor_4_cvae                        | 4_CVAE_NB                  | norman    | reconstruction       | random                   | explained_variance            |  0.87   | nan       |     25.81 |
| nor_4_cvae_heldout_combination    | 4_CVAE_NB                  | norman    | held_out_combination | leave_combinations_out   | pearson_r_mean_shift          |  0.4348 | nan       |     29.9  |


## Headline numbers

| Result | Value | Note |
|---|---|---|
| Baseline (PCA + LogReg), age | 0.9772 | accuracy |
| MLP, age, random split | 0.9904 | accuracy  <- headline |
| MLP, age, leave-one-library-out | 0.6552 | accuracy  <- honest |
| MLP, 16 combinations (chance 0.063) | 0.1148 | accuracy |
| VAE reconstruction | 0.8252 | explained variance |
| CVAE reconstruction | 0.8311 | explained variance |
| CVAE batch leakage (before adversarial) | 0.8586 | probe accuracy |
| CVAE batch leakage (after adversarial) | 0.8168 | probe accuracy  <- key |
|   ... age kept after adversarial | 0.8812 | probe accuracy |
| Held-out combination, NORMAN | 0.4348 | correlation  <- works |
| Held-out combination, YAMANAKA | 0.0741 | correlation  <- fails |

## The finding

The finding: the same model and the same code reach r = 0.435 on Norman (290 combinations, clean labels, real controls) and r = 0.074 on Yamanaka (15 combinations, depth-dependent labels, contaminated controls).