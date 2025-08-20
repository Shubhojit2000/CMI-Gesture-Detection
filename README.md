# 🏆 CMI Gesture Recognition – Subject-Aware Deep Learning Pipeline

## 📌 Competition Overview
This repository contains my solution for the **Child Mind Institute (CMI) BFRB Detection Competition**.

The challenge:  
Can we use **movement, temperature, and proximity sensor data** to differentiate between **Body-Focused Repetitive Behaviors (BFRBs)** such as hair pulling or skin scratching, and **non-BFRB everyday gestures** like adjusting glasses or drinking from a cup?

Data comes from the **Helios wrist-worn device**, which includes:
- **IMU sensors** (accelerometer, gyroscope)  
- **Thermopiles** (temperature / heat detection)  
- **Time-of-Flight (ToF) sensors** (proximity detection)  

The task is to build models that:  
1. Detect whether a gesture is **BFRB-like vs. non-BFRB-like**  
2. Identify the **specific gesture class**  

Evaluation is done under two conditions:  
- **IMU-only** input  
- **IMU + Thermopile + ToF** input  

This research has real-world impact, as it informs whether the extra cost and complexity of thermopiles and ToF sensors are justified for **accurate BFRB detection**, guiding the design of **wearable devices for mental health support**.

---

## ⚙️ Code Features

### 🔹 Part 1: Technique-Wise Breakdown (The *How*)

#### 1. Validation Strategy: Subject-Aware GroupKFold
- **What:** GroupKFold with **subject ID** as the grouping variable  
- **Why:** Prevents data leakage (no subject appears in both train & val). Mimics real-world unseen user scenario → validation score is more reliable  

#### 2. Data Preprocessing & Handling
- **Feature Scaling:** StandardScaler for normalized inputs  
- **Missing Data Handling:** Forward-fill, backward-fill, then zeros  
- **Variable-Length Sequences:** `pad_sequences` with max length at the **95th percentile**  

#### 3. Training & Regularization
- **Class Imbalance:** `compute_class_weight('balanced')`  
- **Mixup Augmentation:** Combines random samples → smoother decision boundaries  
- **Label Smoothing:** Soft targets (e.g., `[0.05, 0.9, 0.05]`) to avoid overconfidence  
- **Learning Rate Scheduling:** `CosineDecayRestarts` to escape local minima  
- **Weight Decay (L2 Regularization):** Applied across Conv/LSTM layers  
- **Dropout:** Robustness against overfitting  
- **Early Stopping:** Stops when validation stops improving (restores best weights)  

#### 4. Inference Strategy: Ensembling
- Train **5 fold models** (GroupKFold)  
- Ensemble = average softmax probabilities across folds  
- Boosts accuracy & stability  

---

### 🔹 Part 2: Architecture-Wise Breakdown (The *What*)

#### 1. Two-Branch Input ("Multi-Modal")
- **IMU branch:** Motion data (accelerometer, gyroscope)  
- **ToF branch:** Proximity & thermopile data  
- Each branch processes features separately before fusion → modality-specialized feature extractors  

#### 2. Feature Extraction Blocks
- **IMU Branch:**  
  - Residual CNN blocks with SE (Squeeze-and-Excitation)  
  - Learns local temporal motion patterns + channel attention  
- **ToF Branch:**  
  - Simpler Conv1D layers for proximity/temperature patterns  

#### 3. Sequence Modeling
- **Fusion via Concatenate** → merges both sensor streams  
- **Bidirectional LSTM (BiLSTM):** Captures long-range dependencies from both past & future context  

#### 4. Attention & Classification
- **Temporal Attention:** Learns which time steps matter most (focus on key moments in a gesture)  
- **MLP Head:** Dense layers → final softmax classification  

---
