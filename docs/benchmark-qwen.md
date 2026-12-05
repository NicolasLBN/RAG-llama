# Comparaison Qwen 2.5 3B vs 1.5B (llama-chat)

Date : 2026-12-05

## Conclusion

Qwen 2.5 **1.5B Instruct Q4_K_M** est retenu pour llama-chat. Une fois réglé, il est environ 2× plus rapide que le 3B en moyenne et en temps max, avec une qualité équivalente sur les valeurs numériques et les procédures courtes. Il demande des garde-fous (`max_tokens`, `repeat_penalty`, consignes du prompt) pour ne pas partir en boucle sur les procédures longues.

## Protocole

- Questions : les 12 cas de `evaluation.json`, posés avec `lang=fr` (y compris les 2 questions en anglais).
- Pipeline complet : `rag.answer_question()`, avec les mêmes extraits pour les deux modèles.
- Une requête de préchauffage avant chaque série.
- Machine : PC de dev, 12 cœurs logiques, 15 Go de RAM, CPU uniquement, llama.cpp avec `-t 4 -c 2048`.
- Temps mesuré : `generation_time` (appel à llama-chat). L'embedding et la recherche prennent environ 0,2 s au total et ne changent pas d'un modèle à l'autre.
- Débit mesuré avec le 3B : environ 41 tokens/s en lecture du prompt, environ 10,5 tokens/s en génération.

Trois configurations :

| Config | Modèle | `max_tokens` | `repeat_penalty` | Prompt |
|---|---|---|---|---|
| 3B | qwen2.5-3b-instruct-q4_k_m | 280 | défaut | d'origine |
| 1.5B | qwen2.5-1.5b-instruct-q4_k_m | 280 | défaut | d'origine |
| 1.5B réglé | qwen2.5-1.5b-instruct-q4_k_m | 150 | 1.1 | + « uniquement la question, 5 étapes max, sans citer les extraits ni les pages » |

## Temps de génération

| Question | 3B | 1.5B | 1.5B réglé |
|---|---|---|---|
| Comment démarrer la machine OPTIJET ? | 3,2 s | 3,8 s | 3,4 s |
| Comment arrêter l'appareil ? | 3,2 s | 1,4 s | 1,5 s |
| Comment remplacer les batteries ? | 7,2 s | 7,0 s | 8,2 s |
| Pression de service max de l'air comprimé ? | 10,3 s | 3,7 s | 3,8 s |
| Pression d'air après 25 m de pose ? | 6,5 s | 2,5 s | 2,6 s |
| Durée de la procédure de profiling ? | 20,7 s | 17,9 s | 8,4 s |
| Niveau d'apparition de Low Batteries ? | 14,5 s | 5,6 s | 6,0 s |
| Le moteur électrique ne démarre pas ? | 5,7 s | 3,7 s | 5,4 s |
| Plage de réglage de Fmax ? | 14,1 s | 5,0 s | 5,4 s |
| Connecter la tablette à l'OptiJet ? | 19,5 s | 18,0 s | 12,6 s |
| What is the maximum operating pressure? | 12,4 s | 3,3 s | 3,4 s |
| **Médiane** | **10,3 s** | **3,8 s** | **5,4 s** |
| **Moyenne** | **10,7 s** | **6,5 s** | **5,5 s** |
| **Max** | **20,7 s** | **18,0 s** | **12,6 s** |

« How do I switch the machine on? » n'apparaît pas dans le tableau : aucun extrait ne passe le seuil, Qwen n'est pas appelé (0,1 s, réponse « pas trouvé » pour toutes les configs).

Le 1.5B sans réglage a la meilleure médiane, mais deux questions partent en boucle jusqu'à `max_tokens` (profiling, tablette). Le 1.5B réglé supprime ces deux cas, au prix de +0 à +1,7 s sur les autres questions.

## Qualité des réponses

| Question | 3B | 1.5B | 1.5B réglé |
|---|---|---|---|
| Démarrer / arrêter | Correct | Correct | Correct |
| Remplacer les batteries | 5 étapes correctes | 4 étapes correctes | Correct, mais commence par des légendes d'image (« 1. Vis du panneau arrière 2. Bouton de déverrouillage ») |
| Pression max (16 bar / 232 psi) | Correct | Correct | Correct |
| Pression après 25 m | Pas trouvé | Pas trouvé | Pas trouvé |
| Durée du profiling | Correct (≈ 8 min) | **Boucle** : 11 étapes répétées, coupé au milieu d'une phrase | Correct (≈ 8 min), mais cite « extrait 1, page 2-2 » |
| Low Batteries (< 30 %) | Correct | Correct (« Selon l'extrait 1… ») | Correct |
| Moteur ne démarre pas | **Pas trouvé** (alors que l'info est dans l'extrait p. 18) | Correct (arrêt d'urgence) | Correct (arrêt d'urgence) |
| Fmax (8–150 N) | Correct | Correct | Correct |
| Connecter la tablette | 4 étapes | **Hors sujet** : enchaîne sur température, GPS, crash test, coupé | 5 étapes, l'étape 4 n'est probablement pas dans le manuel |
| Max operating pressure (10 bar) | Correct + détails | Correct | Correct |

## Problèmes restants

1. **Références aux extraits** : le 1.5B mentionne parfois « l'extrait N » ou une page malgré la consigne.
2. **Légendes d'images dans les extraits** : elles sont recopiées comme des étapes (batteries). C'est à corriger à l'indexation (`ingest.py`).
3. **Petits ajouts du modèle** sur les procédures longues (tablette, étape 4).

## Pistes suivantes

1. **Streaming dans l'UI** (`stream: true` côté llama.cpp, SSE vers `static/index.html`) : le premier mot s'affiche en 1 à 2 s. C'est le plus gros gain ressenti restant.
2. **Retirer les en-têtes « Extrait N [source p.X] »** du prompt envoyé à Qwen : les sources sont déjà affichées à part dans l'UI.
3. **Nettoyer les légendes d'images** à l'indexation.
4. **Ajuster `-t`** au nombre de cœurs physiques de l'HMI cible, et tester `-fa on`, `--mlock`, `-b 512 -ub 512`.
5. **Petits gains Python** (~0,15 s par requête) : mettre en cache `load_synonyms()`, garder la collection Chroma ouverte, réutiliser une `requests.Session`.

## Revenir au 3B

Dans `docker-compose.yaml`, remplacer `qwen2.5-1.5b-instruct-q4_k_m.gguf` par `qwen2.5-3b-instruct-q4_k_m.gguf`, puis :

```bash
docker compose up -d llama-chat
```
