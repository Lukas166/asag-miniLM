# Model training notebook

The model is trained on Google Colab. No local setup is required.

**[Open notebook in Google Colab](https://colab.research.google.com/drive/1wthxqeWDbfksbwAqvex4XX08xtftQuso?usp=sharing)**

The notebook fine-tunes `sentence-transformers/all-MiniLM-L6-v2` on the MohlerASAG dataset. It tries two loss functions (`CoSENTLoss` and `CosineSimilarityLoss`) and picks the best variant by validation Spearman correlation.

## What it produces

After a full run, download these artefacts and place them under `models/`:

| File | Description |
|---|---|
| `models/minilm-asag-finetuned/` | Best fine-tuned model weights |
| `models/minilm-asag-finetuned/calibration.json` | Isotonic calibration breakpoints (only written if calibration improves test RMSE) |

## Reading the result table

The final cell prints Pearson, Spearman, and RMSE for three models (base, CosineSimilarityLoss, CoSENTLoss) on the held-out test set, broken down by subset (`open_ended`, `close_ended`). Higher Spearman and lower RMSE are better.
