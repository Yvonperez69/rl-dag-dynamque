# RL-DAG Dynamique

Projet pedagogique autour d'un agent de reinforcement learning qui apprend a orchestrer plusieurs roles LLM pour produire du code Python.

L'idee est simple : au lieu de demander a un seul modele de tout faire, l'agent PPO choisit a chaque etape quel role appeler dans un mini workflow de generation de code :

- `Analyst` : analyse la tache et prepare une strategie
- `Developer` : genere ou modifie le code
- `Reviewer` : corrige et renforce la solution
- `Tester` : genere des tests
- `Terminate` : arrete l'episode

Un LLM juge evalue ensuite la qualite globale de l'etat courant et alimente la reward.

## Objectif

Ce repository sert surtout a experimenter une idee de recherche/prototypage :

- apprendre une politique de coordination entre plusieurs roles LLM
- evaluer si cette orchestration ameliore la generation de code
- construire progressivement une reward plus robuste que le simple jugement LLM

## Etat actuel

La reward combine principalement :

- une verification de syntaxe Python
- l'execution de tests ou d'un script si disponible
- un score de qualite donne par un LLM juge
- une petite penalite par etape

## Architecture

### Boucle RL

L'environnement principal est defini dans [agent_env.py](/Users/yvonperez/Dropbox/Mac/Documents/COURS/TRDATA/rl-dag-dynamique/agent_env.py). L'observation contient actuellement :

- progression de l'episode
- nombre d'appels `Developer`
- nombre d'appels `Analyst`
- nombre d'appels `Reviewer`
- score de qualite courant

L'agent PPO est implemente dans [train_ppo.py](/Users/yvonperez/Dropbox/Mac/Documents/COURS/TRDATA/rl-dag-dynamique/train_ppo.py).

### Gestion LLM

[llm_manager.py](/Users/yvonperez/Dropbox/Mac/Documents/COURS/TRDATA/rl-dag-dynamique/llm_manager.py) encapsule les appels a Ollama en local.

Par defaut :

- endpoint : `http://localhost:11434`
- modele : `llama3.2:latest`

### Dataset de taches

[dataset.py](/Users/yvonperez/Dropbox/Mac/Documents/COURS/TRDATA/rl-dag-dynamique/dataset.py) contient un petit jeu de taches Python :

- algorithmique simple
- structures de donnees
- parsing de fichiers
- POO
- robustesse / tests
- calcul numerique

## Structure du projet

```text
.
|-- agent_env.py
|-- dataset.py
|-- llm_manager.py
|-- run_training.py
|-- train_ppo.py
|-- run_inference.py
|-- plot_training.py
|-- training/
|-- inference/
|-- policy.pt
`-- training_metrics.csv
```

## Installation

### 1. Environnement Python

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch numpy pandas matplotlib requests pytest sympy
```

Remarque : installe `torch` avec la variante adaptee a ta machine si tu utilises CUDA ou Apple Silicon.

### 2. LLM local avec Ollama

```bash
ollama serve
ollama pull llama3.2:latest
```

Si tu veux utiliser un autre modele, modifie les valeurs par defaut dans [llm_manager.py](/Users/yvonperez/Dropbox/Mac/Documents/COURS/TRDATA/rl-dag-dynamique/llm_manager.py).

## Utilisation

### Entrainement

```bash
python run_training.py
```

Ce script :

- cree un workspace `training/`
- echantillonne des taches depuis `dataset.py`
- entraine la politique PPO
- sauvegarde le modele dans `policy.pt`
- exporte les metriques dans `training_metrics.csv`

### Inference

```bash
python run_inference.py
```

Le script charge `policy.pt`, demande une tache en entree, puis laisse la politique piloter les appels aux roles LLM dans le dossier `inference/`.

### Visualisation des metriques

```bash
python plot_training.py
```

Affiche les courbes principales :

- reward par episode
- policy loss / value loss
- entropie
- qualite finale
- nombre d'appels par role

## Fonctionnement de la reward

Dans l'etat actuel, la reward est calculee a partir de :

1. une recompense de base
2. un bonus si le code genere compile
3. un bonus supplementaire si les tests passent
4. la progression du score du LLM juge entre deux etats
5. une penalite de longueur d'episode

Le juge renvoie un score JSON base sur :

- correction
- completude
- clarte
- coherence logique

## Fichiers generes

- `training/` : fichiers ecrits pendant l'entrainement
- `inference/` : fichiers ecrits pendant l'inference
- `policy.pt` : poids du policy network
- `training_metrics.csv` : historique des metriques d'entrainement

## Limitations actuelles

- Le projet est encore un prototype de recherche, pas un package production.
- Le systeme depend d'un Ollama local accessible.
- La reward reste en grande partie guidee par un LLM juge, donc potentiellement bruyante.
- Il n'y a pas encore de `requirements.txt` ou de configuration packaging.
- [run_training.py](/Users/yvonperez/Dropbox/Mac/Documents/COURS/TRDATA/rl-dag-dynamique/run_training.py) selectionne `cuda` sinon `mps` ; sur une machine CPU-only, il faut adapter ce point.

## Roadmap


Objectif : construire une reward composee plus riche, avec ponderation dynamique entre plusieurs signaux :

- `R_llm` : jugement global du LLM
- `R_test` : succes ou echec des tests
- `R_execution` : nombre de tests, temps d'execution, cout d'execution
- `R_structure` : longueur, complexite, qualite de structure du code

L'idee de fond est d'apprendre non seulement quelle action choisir, mais aussi a terme quelle combinaison de signaux de reward est la plus utile.

## Pistes d'amelioration

- ajouter un vrai systeme de benchmarks et de taches versionnees
- separer proprement les workspaces d'entrainement par episode
- logger davantage le contenu des generations LLM
- introduire des tests de regression sur l'environnement
- comparer plusieurs modeles Ollama et plusieurs formulations de prompts

## Auteur

Projet developpe dans un cadre d'exploration pedagogique autour du RL et de la generation de code assistee par LLM.
