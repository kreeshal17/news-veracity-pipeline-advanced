# News Veracity Pipeline: A Hybrid Machine Learning and Evidence Verification Framework for Fake News Detection

**Dr. S Jerald Nirmmal Kumar**  
Assistant Professor, Department of CSE  
Jain University  

**Krishal Karna**  
[karnakreeshal@gmail.com](mailto:karnakreeshal@gmail.com)  



## Abstract
The rapid spread of misleading digital content has made automated fake news detection an important research and deployment problem. This work presents **News Veracity Pipeline**, a practical hybrid framework that combines classical machine learning for fast article classification with evidence-aware verification for low-confidence cases. The system uses a shared preprocessing pipeline, TF-IDF-based baseline models, an ensemble classifier, and an optional DistilBERT component for higher-capacity environments. A Flask backend exposes the inference workflow through production-oriented APIs, while a React and Tailwind frontend provides a user-facing interface for testing claims, inspecting confidence, and reviewing retrieved evidence. To improve trustworthiness beyond pure classification, the framework introduces a verification stage that uses web evidence retrieval and conservative adjudication when model confidence falls below a threshold. In the currently saved deployment state, the TF-IDF ensemble achieves an observed test accuracy of **0.944** and an observed F1 score of **0.9443**. The project demonstrates that a hybrid, deployment-aware architecture can provide both strong baseline performance and a more interpretable decision pipeline for real-world fake news analysis.

## Keywords
Fake news detection, misinformation analysis, veracity classification, hybrid verification, TF-IDF, ensemble learning, fact verification, evidence retrieval, NLP deployment

## 1. Introduction
Fake news detection has become one of the most visible applications of natural language processing in public-interest computing. Social media, low-friction publishing platforms, and rapidly shared political narratives have made it easy for misleading claims to circulate before they can be manually checked. As a result, computational systems that can support news credibility assessment are increasingly valuable in educational, civic, and media-analysis settings.

However, pure text classification is not enough. A classifier may learn patterns associated with sensational language, political framing, or topic clusters, but classification alone does not guarantee factual correctness. Likewise, web retrieval alone is not reliable, because misleading content may also appear in search results. This motivates a hybrid approach that combines fast machine learning prediction with evidence-aware verification when a model is uncertain.

This paper presents **News Veracity Pipeline**, a full-stack fake news detection framework designed with both research value and practical deployment in mind. The system supports multiple model strategies, reuses saved artifacts to avoid repeated training, and introduces a verification layer that is triggered only when machine-learning confidence is low. The result is a system that is computationally practical on modest hardware while still supporting explainability and evidence inspection.

## 2. Related Work
Prior work in fake news detection broadly falls into three categories: linguistic classification, deep contextual modeling, and external knowledge verification. Classical text classification methods based on bag-of-words and TF-IDF representations remain strong baselines because they are computationally efficient and often surprisingly competitive in binary credibility tasks. More recent transformer-based methods, including BERT and DistilBERT variants, capture richer semantic context and typically improve performance when sufficient resources and training time are available.

At the same time, fact verification research has shown that external evidence is important for claims that cannot be resolved from writing style alone. Retrieval-based methods, evidence ranking, and claim support classification have therefore become common in verification pipelines. The present project draws from both lines of work by combining lightweight supervised classification with a selective verification stage. This approach is especially appropriate for academic demonstration systems that must remain responsive on commodity hardware.

## 3. Problem Statement
The objective of this work is to design a fake news detection framework that satisfies four practical requirements:

1. It must perform binary classification of news content into **REAL** or **FAKE**.
2. It must support both lightweight and stronger inference strategies depending on device capability.
3. It must provide an interpretable verification pathway for uncertain cases.
4. It must be deployable as a real application rather than existing only as an offline experiment.

This project therefore frames fake news detection not only as a classification problem, but as a system design problem involving modeling, evaluation, deployment, and verification under hardware constraints.

## 4. Proposed Methodology
The proposed methodology is divided into four layers: data preprocessing, supervised classification, evidence-based verification, and deployment orchestration.

### 4.1 Data Preparation
The dataset used in the project is stored in `data/news.csv` and contains article `title`, `text`, and `label` fields. Titles and article bodies are merged into a unified content representation. Missing values are removed before processing.

### 4.2 Shared Text Preprocessing
To ensure consistency between training and inference, preprocessing is implemented in a shared utility module. The pipeline performs:

- lowercasing
- regex-based removal of special characters
- spaCy lemmatization
- stop-word filtering

This preprocessing is reused by both the training script and backend inference layer, reducing train-inference drift.

### 4.3 Supervised Classification Models
Three model families are considered in the system design:

1. **TF-IDF + Logistic Regression**
2. **TF-IDF + Voting Ensemble**
3. **DistilBERT for sequence classification**

The TF-IDF models serve as deployment-friendly baselines. DistilBERT is included as a higher-capacity option for stronger hardware environments, but remains optional because transformer fine-tuning is expensive on CPU-only machines.

### 4.4 Hybrid Verification Strategy
The pipeline first performs ML inference. If the prediction confidence is lower than a configured threshold, a secondary verification stage is triggered. This verification stage retrieves evidence, ranks sources conservatively, and produces a support, contradiction, or inconclusive signal. The final score combines the model-derived probability of the article being real with the verification score:

`final_score = (ml_real_score * 0.6) + (search_score * 0.4)`

This strategy allows fast high-confidence predictions to remain efficient while routing uncertain cases through evidence inspection.

## 5. System Architecture
The architecture is organized as a training layer, serving layer, verification layer, and frontend interaction layer.

```text
                     +----------------------+
                     |   data/news.csv      |
                     | title | text | label |
                     +----------+-----------+
                                |
                                v
                     +----------------------+
                     | utils/preprocess.py  |
                     | regex + spaCy lemmas |
                     +----------+-----------+
                                |
            +-------------------+-------------------+
            |                                       |
            v                                       v
 +---------------------------+         +---------------------------+
 | TF-IDF + Logistic Reg.    |         | DistilBERT (optional)     |
 | TF-IDF + Voting Ensemble  |         | high-capacity deployment  |
 +-------------+-------------+         +-------------+-------------+
               |                                       |
               +-------------------+-------------------+
                                   v
                    +-------------------------------+
                    | models/ + best_model_info.json|
                    +---------------+---------------+
                                    |
                                    v
                    +-------------------------------+
                    | backend/app.py (Flask API)    |
                    | predict | model-info | health |
                    +---------------+---------------+
                                    |
                        low confidence trigger
                                    |
                                    v
                    +-------------------------------+
                    | utils/verifier.py             |
                    | Wikipedia + trusted sources   |
                    | Gemini / heuristic adjudicate |
                    +---------------+---------------+
                                    |
                                    v
                    +-------------------------------+
                    | frontend/index.html           |
                    | React + Tailwind UI           |
                    +-------------------------------+
```

## 6. Dataset and Preprocessing
The dataset consists of binary-labeled news content categorized as **REAL** or **FAKE**. The preprocessing module was designed as a reusable component rather than an ad hoc notebook step. This decision was important for production consistency, since the backend must apply the same normalization strategy used during training.

After combining the title and body text, the preprocessing stage normalizes the input and performs lemmatization. Although this introduces computational overhead during training and evaluation, it helps reduce lexical sparsity and improves feature quality for classical models.

## 7. Model Design
### 7.1 TF-IDF + Logistic Regression
This model is the lightweight baseline and is best suited for low-end devices or rapid inference settings. Logistic regression provides strong linear classification performance over sparse text features and remains a robust baseline in many text classification tasks.

### 7.2 TF-IDF + Voting Ensemble
The ensemble combines Logistic Regression, a calibrated LinearSVC branch, and Multinomial Naive Bayes. This model was chosen to balance discriminative strength, linear-margin modeling, and probabilistic lexical modeling. In the saved project state, it is the strongest available model artifact.

### 7.3 DistilBERT
DistilBERT is included as the high-accuracy option. It is more expressive than the TF-IDF baselines, but its training cost is significantly higher, especially on CPU-only systems. For that reason, the project treats DistilBERT as optional and hardware-aware rather than mandatory.

## 8. Hybrid Verification Framework
The hybrid verification stage is intended to make uncertain predictions more defensible. Instead of assuming that search results alone imply truth, the system prioritizes a more conservative logic:

- retrieve candidate evidence
- prefer structured or trusted sources
- pass only retrieved snippets into an evidence-based adjudication step
- avoid making strong claims when evidence is sparse or conflicting

The verifier uses Wikipedia and trusted-domain weighting with web fallback. In the latest system version, evidence adjudication can also be handled through a constrained LLM step that is instructed to use only provided evidence and return a conservative JSON verdict.

## 9. Experimental Setup
The project uses a standard train-test split:

- training set: 80%
- test set: 20%
- `random_state = 42`

Evaluation metrics include:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix
- ROC-AUC where applicable

The implementation also supports generation of paper/report artifacts from saved model checkpoints so that evaluation plots can be reproduced without retraining the models.

## 10. Results and Discussion
The strongest currently saved classical model is the TF-IDF voting ensemble. Observed saved-model metrics available from the project are:

- Test Accuracy: **0.944**
- Test F1 Score: **0.9443**

These values suggest that classical sparse feature models remain highly effective for this dataset. This is especially notable given their significantly lower computational cost compared with transformer fine-tuning.

### Table 1. Model Performance Comparison

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | Inference Time |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | Placeholder | Placeholder | Placeholder | Placeholder | Placeholder | Placeholder |
| TF-IDF + Voting Ensemble | 0.944 | Placeholder | Placeholder | 0.9443 | Placeholder | Placeholder |
| DistilBERT | Not available in current CPU-only saved state | Not available | Not available | Not available | Not available | Not available |

### Table 2. Hybrid vs ML-Only Evaluation

| System | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| ML Only | Placeholder | Placeholder | Placeholder | Placeholder |
| ML + Verification | Placeholder | Placeholder | Placeholder | Placeholder |

### Table 3. Deployment Strategy Mapping

| Mode | Model |
|---|---|
| lightweight | TF-IDF + Logistic Regression |
| balanced | TF-IDF + Voting Ensemble |
| high_accuracy | DistilBERT when available |
| auto | Best available saved model |

From a deployment perspective, the ensemble represents the strongest practical choice for this project’s current environment. DistilBERT remains valuable as a design extension, but the classical models are more realistic for consistent use on limited hardware.

## 11. Error Analysis
A recurring challenge in fake news detection is that style-based or lexical models may classify ideologically charged or emotionally written content as fake even when factual grounding is mixed. Conversely, plausible writing style can make fabricated claims look realistic. This is exactly why the hybrid verification layer is useful: it adds a second decision path for uncertain cases instead of trusting classification alone.

Another important challenge observed in the project is that retrieved web evidence may itself be incomplete or noisy. Search snippets, summaries, and incomplete extracts can be misleading when taken in isolation. For that reason, the latest verification logic was made intentionally conservative.

## 12. Limitations
This work has several practical limitations:

1. DistilBERT training is expensive on CPU-only hardware and may be skipped in practice.
2. Live evidence verification depends on network access and source availability.
3. The verification layer is supportive rather than authoritative; it improves interpretability, but does not solve factual truth in the strongest epistemic sense.
4. Full transformer benchmarking was not always feasible in the current hardware environment.
5. Some metrics and plots may depend on saved artifacts rather than a freshly rerun full experiment.

## 13. Future Work
Several improvements can extend this project into a stronger conference-ready system:

- train and benchmark DistilBERT fully on GPU hardware
- add domain-specific source credibility modeling
- incorporate claim decomposition instead of whole-article verification
- support multilingual fake news detection
- add temporal reasoning for evolving claims
- include calibration analysis and uncertainty-aware threshold tuning

## 14. Conclusion
This paper presented **News Veracity Pipeline**, a hybrid fake news detection framework designed to bridge the gap between machine learning experimentation and practical deployment. The project combines reusable preprocessing, efficient TF-IDF baselines, an ensemble classifier, optional transformer support, and an evidence-aware verification layer for uncertain cases. The current saved-model results show that classical methods remain highly competitive for this dataset, while the broader architecture provides a realistic foundation for future research and stronger deployment-grade verification. Overall, the system demonstrates that effective fake news detection is not only about maximizing classification accuracy, but also about building a trustworthy and usable inference workflow.

## 15. References
[1] Placeholder reference for fake news detection literature.  
[2] Placeholder reference for BERT and DistilBERT-based text classification.  
[3] Placeholder reference for fact verification and evidence retrieval systems.  
[4] Placeholder reference for misinformation detection in social media contexts.  

## Author Note
This paper is based on an implemented end-to-end system that includes data preprocessing, saved model artifacts, API deployment, a user interface, and a hybrid evidence verification workflow.

## Suggested Alternate Titles
1. News Veracity Pipeline: A Hybrid Framework for Fake News Detection and Evidence Verification  
2. A Deployment-Oriented Fake News Detection System with Selective Evidence Verification  
3. Hybrid Veracity Analysis for News Content Using Sparse Classification and Web Evidence  
4. Towards Practical Fake News Detection: Combining Machine Learning with Evidence-Based Verification  
5. A Full-Stack Hybrid Architecture for Fake News Classification and Claim Verification  

## Conference Submission Summary
This paper presents a practical fake news detection framework that combines efficient machine learning classification with selective evidence-based verification. The system is designed for real deployment constraints, supports multiple model strategies, and introduces a conservative hybrid reasoning layer for uncertain predictions, making it suitable for both academic evaluation and applied demonstrations.
