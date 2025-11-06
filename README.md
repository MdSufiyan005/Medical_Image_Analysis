# Medical Vision-Language Model Fine-Tuning with LoRA

A comprehensive study on fine-tuning large vision-language models for medical question answering using Low-Rank Adaptation (LoRA) technique with the Unsloth library.

## 🎯 Overview

This project explores the fine-tuning of multiple vision-language models for medical applications, specifically focusing on Visual Question Answering (VQA) tasks. 

## 🤖 Models Evaluated

### Model Comparison Summary

| Model | Base Architecture | Parameters | LoRA Rank | Alpha | Max Steps | Final Loss | Avg Loss |
|-------|------------------|------------|-----------|--------|-----------|------------|----------|
| **Qwen 8B Instruct** | Qwen 8B | 8B | 16 | 32 | 40 | 0.2119 | 0.4616 |
| **Qwen3-VL-2B-Instruct** | Qwen3-VL-2B | 2B | 16 | 32 | 40 | 0.2594 | 0.5055 |
| **Qwen2-VL-7B** | Qwen2-VL | 7B | 16 | 32 | 50 | 1.27 | 1.5580 |
| **Qwen-VL-2B-BNB-4bit** | Qwen-VL | 2B | 16 | 32 | 60 | 1.53 | 1.5879 |

## 🔍 Key Findings

### 🚨 Critical Discovery: Training Order Matters

**The order and type of training data significantly impacts model performance:**

- ✅ **Successful Strategy**: Training on **open-ended questions first** (descriptive VQA) → then closed-ended questions
- ❌ **Poor Performance**: Training directly on **closed-ended datasets** (Yes/No, Multiple Choice)

### Performance Issues with Closed-Ended Training

When models were fine-tuned exclusively on closed-ended datasets:
- Severely degraded performance on both open and closed-ended questions
- Poor understanding of medical terminology and disease concepts
- Significant hallucination issues
- Inability to generalize to unseen medical scenarios

### Success with Open-Ended Pre-training

After pre-training on open-ended VQA tasks:
- ✨ **Dramatic improvement** in overall performance
- Better comprehension of medical terms and disease relationships
- Reduced hallucination
- Strong performance on **both** open-ended and closed-ended questions during inference

## 📊 Dataset Information

### Initial Fine-Tuning Datasets (Models 1 & 2)

Combined dataset of **12,149 samples** from:
- `robailleo/medical-vision-llm-dataset`
- `ImageClef-2019-VQA-Med-Training`
- `alvinl29/medical-imaging-combined`

### Fine-Tuning Dataset (Models 3 & 4)

- `PubMed Vision Dataset**: 6,666 data points`

**Key Dataset Characteristics:**
- 🎯 Multiple images per question
- 📝 Rich, detailed explanations
- 🔄 Diverse medical imaging modalities
- 📚 Complex medical scenarios

**Why This Dataset Worked Better:**
1. **Multiple Images per Question**: Enabled better visual context understanding
2. **Detailed Explanations**: Provided rich semantic information
3. **Varied Perspectives**: Same concept shown from different angles/modalities
4. **Enhanced Generalization**: Model learned robust feature representations

### Evaluation Dataset

**VQA-RAD**: 2,248 test samples for comprehensive evaluation for evaluating model -> Qwen 8B Instruct and Qwen3-VL-2B-Instruct

**flaviagiammarino/VQA-RAD** : 451 test samples for open/close end evaluation for model -> Qwen-2vl-7B and Qwen-2vl-2B 


## ⚙️ Fine-Tuning Configuration

### LoRA Hyperparameters

```python
lora_config = {
    "r": 16,                    # LoRA rank
    "alpha": 32,                # LoRA alpha
    "target_modules": [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ],
    "lora_dropout": [0.0,0.01,0.05,]  # Varied by model
    "bias": "none",
    "task_type": "CAUSAL_LM"
}
```

### Training Configuration

```python
training_args = {
    "optimizer": "adamw_8bit",
    "learning_rate": 2e-4,
    "max_steps": [40, 40, 50, 60],  # Varied by model
    "warmup_steps": 5,
    "logging_steps": 1,
    "per_device_train_batch_size": 2,
    "gradient_accumulation_steps": 4
}
```

### Optimization 

- **Unsloth**: Optimized LoRA implementation for faster training
- **4-bit Quantization**: BNB (Bits and Bytes) for memory efficiency

## 📈 Results & Performance

### Model 1: Qwen 8B Instruct

| Metric | Value |
|--------|-------|
| Overall Exact Match Accuracy | **50.35%** |
| Closed-ended Accuracy | **78.10%** |
| Closed-ended Precision | **78.93%** |
| Closed-ended Recall | **70.31%** |
| Closed-ended F1 Score | **74.37%** |

### Model 2: Qwen3-VL-2B-Instruct

| Metric | Value |
|--------|-------|
| Overall Exact Match Accuracy | **43.64%** |
| Closed-ended Accuracy | **71.63%** |
| Closed-ended Precision | **73.59%** |
| Closed-ended Recall | **58.02%** |
| Closed-ended F1 Score | **64.89%** |

### Model 3 AND 4: 
![Training Loss Comparison](Images/modelv1.png)
![Training Loss Comparison](Images/modelv2.png)
### Performance Comparison

![Training Loss Comparison](Images/loss_train.png)
![Training Loss Comparison](Images/train_loss.png)


## 💡 Critical Insights


## 📚 References

- **LoRA**: [Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- **Unsloth**: [Optimized Fine-Tuning Library](https://github.com/unslothai/unsloth)
- **VQA-RAD**: Visual Question Answering in Radiology Dataset
- **PubMed Vision**: Medical imaging dataset from PubMed publications

---

**⚠️ Medical Disclaimer**: These models are for research purposes only and should not be used for clinical decision-making without proper validation.