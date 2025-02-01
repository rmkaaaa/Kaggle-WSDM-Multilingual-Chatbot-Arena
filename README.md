# Multilingual Chatbot Arena · WSDM Cup

[Competition](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena) · Which of two replies did the user prefer?

A CPU baseline using reply structure and overlap with the prompt. Model identities and language labels are unavailable at inference and excluded from training.

## Validation

The 48,439 pairs split into 38,775 training and 9,664 validation rows. Identical prompts after trimming and case folding stay together. Reversing a pair negates the features and reverses the label. Training includes both orders and inference averages complementary probabilities. Exact ties go to B.

The three public test rows check the file format only. All reported figures come from one local split used to compare candidates.

Git author and committer dates were reconstructed retrospectively to reflect a 2025 study schedule.
