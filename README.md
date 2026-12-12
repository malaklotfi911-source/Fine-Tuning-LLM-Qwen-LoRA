# Fine-Tuning LLM — Qwen2.5-1.5B-Instruct avec LoRA

Activité pratique n°6 — Fine-tuning des LLMs.

Le modèle `Qwen/Qwen2.5-1.5B-Instruct` est adapté par **fine-tuning SFT avec LoRA** pour classer une tâche écrite en français. À partir d'une description libre, il doit répondre **uniquement** avec un objet JSON :

```json
{"categorie": "bug", "priorite": "haute", "bloquant": true}
```

- `categorie` : developpement, bug, reunion, redaction, analyse_donnees, administratif, support_client, autre
- `priorite` : haute, moyenne, basse
- `bloquant` : true ou false

## Contenu du dépôt

| Fichier | Rôle |
|---|---|
| `finetune_classification.ipynb` | Notebook complet, exécuté avec ses résultats (Google Colab, GPU T4) |
| `train.jsonl` | 24 exemples d'entraînement |
| `val.jsonl` | 7 exemples de validation et de test |

## Démarche

1. **Évaluation du modèle de base** sur `val.jsonl` (résultat de référence).
2. **Fine-tuning SFT avec LoRA** sur `train.jsonl` (r = 16, alpha = 32, dropout = 0,05, toutes les couches linéaires, soit 18,5 M paramètres entraînés sur 1,56 Md : 1,18 %).
3. **Sauvegarde** de l'adaptateur (74 Mo), puis **rechargement** sur le modèle de base.
4. **Évaluation du modèle adapté** avec les mêmes critères, et comparaison.
5. **Fusion** de l'adaptateur dans le modèle de base, sauvegarde et vérification du modèle fusionné.

Paramètres d'entraînement : 5 epochs, learning rate 2e-4 (cosine, 2 pas de warmup), batch effectif 8, graine 42, validation à chaque epoch, meilleur checkpoint conservé.

## Résultats

Évaluation sur `val.jsonl` (7 exemples) :

| Métrique | Modèle de base | Modèle fine-tuné (LoRA) | Modèle fusionné |
|---|---|---|---|
| JSON valide | 29 % | **100 %** | 100 % |
| Catégorie correcte | 14 % | **86 %** | 86 % |
| Priorité correcte | 29 % | **71 %** | 71 % |
| Bloquant correct | 14 % | **71 %** | 71 % |
| Correspondance exacte (3 champs) | 0 % | **57 %** | 57 % |

Loss de validation par epoch : 0,1373 → 0,0679 → **0,0455** → 0,0508 → 0,0496 (meilleur checkpoint : epoch 3, perplexité ≈ 1,05).

Exemple (« Corriger le bug d'affichage du panier sur iPhone ») :

- Base : un JSON avec un champ `description` en trop, entouré de balises markdown.
- Fine-tuné : `{"categorie": "bug", "priorite": "basse", "bloquant": false}`.

### Analyse

- Le modèle de base comprend vaguement la tâche mais ne respecte pas le format : balises ```` ```json ````, champs ajoutés, catégories mal choisies. Seules 29 % de ses sorties sont un JSON valide.
- Après LoRA, toutes les sorties sont des JSON valides et la correspondance exacte passe de 0 % à 57 %.
- Le modèle fusionné donne exactement les mêmes scores que l'adaptateur : la fusion ne dégrade rien et supprime le besoin de PEFT à l'inférence.
- Erreurs restantes : surtout la priorité et le caractère bloquant (par exemple « L'application plante au démarrage sur Android 14 » prédit en priorité basse), et une question hors sujet classée en `reunion` au lieu de `autre`.

## Limites

- Les jeux de données sont très petits (24 exemples d'entraînement, 7 de validation). Chaque exemple de validation pèse environ 14 points de pourcentage.
- `val.jsonl` sert à la fois à choisir le meilleur checkpoint et à évaluer : les scores sont **légèrement optimistes**. Un vrai `test.jsonl` séparé serait nécessaire.
- L'adaptateur (`./adaptateur`, 74 Mo) et le modèle fusionné (`./modele_fusionne`, plusieurs Go) ne sont pas versionnés ici : ils sont régénérés par le notebook.
- Pistes : plus d'exemples variés (cas ambigus, phrases courtes, fautes de frappe), analyse des erreurs, décodage contraint par un schéma JSON.

## Adaptations pour Google Colab (GPU T4)

- La T4 ne gère pas `bfloat16` de façon native : le modèle est chargé en `float32` et `bf16=False`.
- Avec la version récente de `transformers`, `warmup_ratio` n'est plus accepté : remplacé par `warmup_steps=2` (environ 10 % des 15 pas).
