# Rapport professionnel - Projet ChatBot RAG

**Date :** 5 mai 2026
**Projet :** Chatbot intelligent basé sur un système RAG (Retrieval Augmented Generation)
**But :** expliquer clairement le fonctionnement du chatbot, détailler les technologies utilisées, exposer le cycle de traitement des données et ajouter les points importants observés.

---

## 1. Présentation générale

Ce projet met en place un système de chatbot capable de répondre à des questions en s'appuyant sur des documents de référence. Il se compose d'un backend Python qui gère la logique RAG et d'une interface frontend Angular qui offre une expérience utilisateur fluide.

Le principe fondamental est le suivant :
- un utilisateur pose une question,
- le backend recherche les informations les plus pertinentes dans une base de connaissances vectorielle,
- le système enrichit la question avec ce contexte,
- un modèle de langage génère une réponse informée.

L'approche RAG combine la recherche documentaire et la génération de texte pour limiter les hallucinations et améliorer la qualité des réponses.

---

## 1.1. Contexte du projet

Ce projet est conçu pour démontrer une application concrète de l'intelligence artificielle dans un assistant de conversation. Il vise à exploiter des documents existants pour répondre aux questions des utilisateurs sans dépendre uniquement d'un modèle de langage génératif.

La valeur ajoutée est de rendre les réponses du chatbot traçables, basées sur un corpus documentaire local et enrichi. Dans ce cas, les documents de référence sont des fichiers PDF qui constituent la base de connaissances du système.

Le projet illustre plusieurs objectifs opérationnels :
- fournir une réponse pertinente à partir de sources fiables,
- réduire les risques d'hallucinations en utilisant le contexte documenté,
- proposer une architecture modulaire permettant d'ajouter ou de remplacer des sources de données,
- séparer clairement l'interface utilisateur de la logique métier et du traitement IA.

Cette section situe le projet comme un prototype avancé d'assistant intelligent orienté connaissance, adapté à des usages où la précision documentaire est essentielle.

---

## 2. Architecture globale

Le système se distingue en trois couches principales:

1. **Couche présentation (frontend)**
   - Application Angular
   - Interface de chat
   - Envoi de la question au backend
   - Affichage de la réponse et des états (chargement, erreur)

2. **Couche application (backend)**
   - API REST Flask
   - Traitement des questions
   - Orchestration du pipeline RAG
   - Vérification de l'état du système

3. **Couche données et IA**
   - Indexation des documents et stockage vectoriel
   - Recherche par similarité
   - Passage de contexte au modèle de génération
   - Appel à l'API Groq pour le modèle LLaMA 3.1

Cette organisation permet de séparer clairement l'interface utilisateur, la logique métier et le traitement des données.

---

## 3. Cycle de traitement des données

Le cycle de fonctionnement du chatbot se déroule en plusieurs étapes successives :

### 3.1. Ingestion et préparation des documents

Les documents sources sont stockés dans un dossier dédié. Ces documents sont des fichiers PDF qui représentent la base de connaissances du chatbot.

Le backend réalise les actions suivantes :
- lecture des fichiers PDF,
- extraction du texte brut,
- segmentation du texte en fragments exploitables,
- nettoyage et normalisation des passages.

Chaque fragment est enrichi de métadonnées (nom du fichier, numéro de page, position dans le document) pour assurer la traçabilité.

### 3.2. Transformation en vecteurs (embeddings)

Chaque fragment de texte est converti en une représentation numérique de dimension fixe. Cette représentation est appelée embedding.

Le modèle choisi pour les embeddings est un modèle HuggingFace orienté recherche sémantique. Il produit des vecteurs de dimension 768 capables de capturer le sens du texte plutôt que sa structure littérale.

Ces vecteurs sont ensuite stockés dans une base de données vectorielle locale, ChromaDB, qui permet de retrouver rapidement les fragments les plus proches d'une requête.

### 3.3. Recherche de similarité (retrieval)

Lorsqu'une question arrive, elle est également convertie en vecteur. Le système compare ce vecteur de question aux vecteurs des fragments indexés.

La base vectorielle effectue une recherche de voisinage le plus proche (Top-K). Elle classe les fragments par mesure de similarité sémantique et renvoie les éléments les plus pertinents.

L'objectif est de récupérer un ensemble de passages de documents qui contiennent les informations les plus adaptées à la question posée.

### 3.4. Construction du contexte

Les passages les plus pertinents sont assemblés pour former un contexte documentaire. Ce contexte est structuré de manière à être facilement intégré dans une requête de génération.

Une formulation de type "contexte + consigne + question" permet au modèle de langage de comprendre qu'il doit s'appuyer uniquement sur les informations récupérées et ne pas inventer de réponses.

### 3.5. Génération de la réponse

Le backend envoie le contexte et la question enrichie au modèle de génération via une API externe. Le modèle utilisé dans ce projet est un modèle LLaMA 3.1 fourni par Groq.

Le modèle produit une réponse textuelle cohérente, fondée sur le contexte fourni. Le backend renvoie ensuite cette réponse au frontend avec la liste des sources utilisées.

### 3.6. Retour à l'utilisateur

Le frontend reçoit la réponse et l'affiche dans la fenêtre de chat. Il peut aussi indiquer si une nouvelle question est en cours de traitement ou si une erreur s'est produite.

Cette boucle constitue le cycle principal du chatbot.

---

## 4. Composants techniques

### 4.1 Backend Python

Le backend repose sur Flask, un micro-framework Python bien adapté aux API REST.

Ses responsabilités principales sont :
- recevoir les requêtes utilisateur,
- valider et normaliser les données entrantes,
- orchestrer le traitement RAG,
- formater les réponses JSON,
- fournir un point de contrôle de l'état du système.

Ce backend contient également la logique d'initialisation des modèles et de la base vectorielle.

### 4.2 Frontend Angular

L'application Angular gère l'interface utilisateur et la communication avec le backend.

Les points clés sont :
- un composant de chat pour saisir la question,
- un service HTTP dédié pour appeler l'API,
- une gestion de l'état de chargement,
- l'affichage des messages utilisateur et bot.

Cette structure sépare proprement l'expérience utilisateur de la logique métier.

### 4.3 LangChain

LangChain est utilisé comme couche d'orchestration. Il permet de structurer le flux de manipulation des documents, des embeddings et des appels au modèle.

Dans ce projet, LangChain assure :
- l'extraction et le découpage des documents,
- la génération des embeddings,
- la création de la base vectorielle,
- la connexion avec le modèle de génération.

### 4.4 ChromaDB

ChromaDB est la base de données vectorielle utilisée pour stocker les embeddings et effectuer les recherches de similarité.

Ses avantages dans ce contexte sont :
- persistance locale,
- recherche rapide par similarité,
- stockage des métadonnées associées aux fragments de texte.

### 4.5 Modèles IA

Le projet utilise deux familles de modèles :

- un modèle d'embeddings multi-langue pour la recherche sémantique,
- un modèle de génération LLaMA pour produire les réponses.

Le modèle de génération est appelé via l'API Groq, ce qui permet de déléguer la partie calcul intense à un service spécialisé.

---

## 5. Explication du fonctionnement RAG

Le principe de RAG est de combiner :
- une recherche documentaire fiable,
- une génération de texte informée par ce contexte.

### 5.1 Recherche documentaire

La première phase consiste à retrouver les informations pertinentes dans le corpus. Cette recherche n'est pas basée sur des mots-clés seuls, mais sur la similarité sémantique entre la question et les fragments du corpus.

Cela permet de gérer des formulations variées et des questions exprimées de manière naturelle.

### 5.2 Augmentation du prompt

Une fois les fragments pertinents identifiés, ils sont utilisés comme contexte pour le modèle. Le prompt envoyé au modèle contient explicitement le texte récupéré et des instructions portant sur l'usage exclusif de ce contexte.

Cette méthode réduit le risque que le modèle se contente d'inventer des réponses sans lien avec le corpus.

### 5.3 Génération contrôlée

La génération est réalisée en s'appuyant uniquement sur le contexte fourni. Le modèle produit une réponse structurée et pertinente en tenant compte des passages extraits.

La réponse retournée comprend également les sources de documents utilisées, ce qui renforce la traçabilité.

---

## 6. Flux de traitement détaillé

Le flux de traitement du chatbot s'articule autour de quatre grandes étapes :

1. **Réception de la question**
   - l'utilisateur envoie une question depuis l'interface,
   - le frontend transmet une requête HTTP au backend.

2. **Recherche et extraction de contexte**
   - le backend convertit la question en représentation vectorielle,
   - il interroge la base ChromaDB pour retrouver les fragments les plus similaires,
   - il assemble ces fragments en un contexte cohérent.

3. **Appel au modèle**
   - le backend envoie le contexte et la question au modèle de génération,
   - le modèle renvoie une réponse textuelle.

4. **Renvoi de la réponse**
   - le backend formate la réponse,
   - il inclut les sources identifiées,
   - il retourne le résultat au frontend.

Ce flux itératif se répète pour chaque question, permettant une interaction continue avec l'utilisateur.

---

## 7. Technologies et rôle de chacune

| Technologie | Rôle | Commentaire |
|------------|------|-------------|
| Flask | Backend API | Gère les requêtes, les réponses et la logique métier |
| Angular | Frontend | Interface utilisateur et appels API |
| LangChain | Orchestration RAG | Structure le pipeline de récupération et de génération |
| ChromaDB | Base vectorielle | Stocke les embeddings et effectue la recherche par similarité |
| Groq / LLaMA | Génération de texte | Produit les réponses à partir du contexte |
| sentence-transformers | Embeddings | Convertit le texte en vecteurs sémantiques |
| python-dotenv | Configuration | Charge la variable d'environnement pour l'API clé |

---

## 8. Points importants et recommandations

### 8.1 Limites actuelles

- le modèle de génération dépend d'un service externe (Groq), ce qui peut entraîner une latence variable;
- la base ChromaDB est locale, donc adaptée à des corpus de taille moyenne mais peut nécessiter redimensionnement pour des volumes très importants;
- la qualité de la réponse dépend de la qualité des documents sources et de leur indexation.

### 8.2 Points de vigilance

- il est essentiel de maintenir une bonne segmentation du texte pour éviter les fragments trop longs ou trop courts;
- les métadonnées de source doivent être conservées pour permettre la traçabilité des réponses;
- la gestion des erreurs et des états d'initialisation du système doit être robuste.

### 8.3 Recommandations techniques

- ajouter une vérification de disponibilité du service Groq avant chaque usage;
- mettre en place un mécanisme de cache pour les requêtes fréquentes afin de réduire la latence;
- prévoir un comportement de secours lorsque le contexte récupéré est insuffisant.

### 8.4 Améliorations possibles

- ajouter un module de re-ranking pour ordonner plus finement les fragments récupérés;
- intégrer un historique de conversation pour enrichir le contexte multi-tour;
- proposer une interface de gestion des documents sources pour faciliter l'ajout et le retrait de fichiers;
- prévoir un mode d'acceptation des réponses par l'utilisateur afin d'améliorer la qualité au fil du temps.

---

## 9. Conclusion

Ce rapport décrit le fonctionnement du chatbot comme une chaîne organisée de collecte, de transformation, de recherche et de génération. Le cœur du système est le couplage entre la recherche vectorielle et la génération de texte, qui permet de fournir des réponses mieux ancrées dans un corpus documentaire.

L'architecture retenue est adaptée à un projet de démonstration ou de prototype avancé, avec une possibilité d'extension vers un déploiement plus robuste et scalable.

---

## 10. Observation importante

Le facteur déterminant de la qualité globale est la qualité des sources documentaires et de leur indexation. Un corpus propre et bien structuré produit des réponses bien plus fiables qu'un corpus non nettoyé.
