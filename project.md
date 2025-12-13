# LLM-Augmented Training for Resource Efficient Sentiment Classification
## Abstract

**Problem:** Large Language Models (LLMs) are resource-intensive during inference.

**Solution:** Use a small model for inference and leverage LLMs only during training to improve performance on challenging samples where small models typically fail.

## Introduction

DistilBERT-base-uncased has only 66 million parameters, whereas baseline models contain significantly larger numbers of parameters (11B, 20B, 175B). The proposed model ensures substantially lower computational requirements during inference while maintaining competitive performance.

## Contributions

1. Achieve results comparable to baseline models using very small models instead of LLMs
2. Introduce augmented supervision during training by mixing synthetic and real data
3. Provide comprehensive experimental validation

## Proposed Model

### Training Pipeline

1. **Stage 1 - Initial Training:** Train the initial model using the training set for 2 epochs
2. **Error Analysis:** Predict all samples from the training set using the initial model
3. **Identify Failures:** Find incorrectly predicted samples from the training set
4. **Data Augmentation:** Generate 10 augmented sentences with labels for each incorrectly predicted sample using an LLM
5. **Stage 2 - Refined Training:** Load the initially trained model and train it by mixing the original training set with augmented sentences and labels using early stopping (patience = 3)
6. **Evaluation:** Generate classif../ication report to evaluate the results using the final model

## Comparison with State-of-the-Art Research

**Reference Paper:** Sentiment Analysis in the Era of Large Language Models: A Reality Check  
**URL:** https://aclanthology.org/2024.findings-naacl.246.pdf  
**Baseline Results:** 
| Model | Parameters | Accuracy |
|-------|-----------|----------|
| Random Baseline | - | 52.40% |
| Majority Baseline | - | 46.80% |
| Flan-T5 | 11B | 86.60% |
| **Flan-UL2** | **20B** | **97.40%** |
| text-003 | 175B | 90.60% |
| ChatGPT | N/A | 94.20% |
| T5-large (SLM) | 770M | 93.93% |

## Experimental Setup

**Dataset:** IMDB  
- Training samples: 25,000  
- Test samples: 25,000

**Model:** distilbert-base-uncased (66 million parameters)

## Results

### 1. Initial Results (Stage 1) - 2 Epochs on Training Set

```
              precision    recall  f1-score   support

    Negative     0.9478    0.8954    0.9209     12500
    Positive     0.9009    0.9507    0.9251     12500
    accuracy                         0.9231     25000
   macro avg     0.9244    0.9231    0.9230     25000
weighted avg     0.9244    0.9231    0.9230     25000
```

### 2. Final Model (Stage 2) - Training Set Mixed with Augmented Data

```
              precision    recall  f1-score   support

    Negative     0.9360    0.9297    0.9329     12500
    Positive     0.9302    0.9365    0.9333     12500
    accuracy                         0.9331     25000
   macro avg     0.9331    0.9331    0.9331     25000
weighted avg     0.9331    0.9331    0.9331     25000
```

**Improvement:** +1.0 percentage point accuracy (92.31% → 93.31%)

## Ablation Study

### Training on Augmented Data Only (No Mixing)

```
              precision    recall  f1-score   support

    Negative     0.9231    0.9262    0.9246     12500
    Positive     0.9260    0.9228    0.9244     12500
    accuracy                         0.9245     25000
   macro avg     0.9245    0.9245    0.9245     25000
weighted avg     0.9245    0.9245    0.9245     25000
```

**Analysis:** Training on augmented data alone achieves 92.45% accuracy, which is better than the initial model (92.31%) but worse than the mixed approach (93.31%). This demonstrates that mixing real and augmented data is superior to using augmented data in isolation.

## Conclusion

The proposed approach achieves lower computational requirements during inference due to the small model size (66M parameters) while incorporating targeted assistance from LLMs during training. By selectively augmenting difficult samples, we achieve a 1.0 percentage point improvement in accuracy over standard training, demonstrating that LLM-assisted training can enhance small model performance without the inference-time costs of deploying large models.

## Key Advantages

- **Efficient Inference:** 66M parameters vs. 11B-175B baseline models
- **Targeted Improvement:** LLM assistance focused on challenging samples
- **Practical Performance:** 93.31% accuracy on IMDB sentiment analysis
- **Cost-Effective:** LLM costs incurred only during training, not inference
