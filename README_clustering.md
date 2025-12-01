# Persian Comment Clustering - Complete Solution

This solution clusters Persian comments with **multi-label assignment** and **outlier detection**.

## Files Created

1. **[cluster_comments.py](cluster_comments.py)** - Basic clustering script
2. **[cluster_comments_enhanced.py](cluster_comments_enhanced.py)** - **Enhanced version with all features**

## Features Implemented

### 1. Core Clustering
- ✅ **Persian text normalization** (handles ک/ی variations)
- ✅ **Semantic embeddings** using multilingual transformer models
- ✅ **HDBSCAN clustering** (allows natural outlier detection)
- ✅ **Multi-label assignment** (comments can belong to multiple groups)
- ✅ **Configurable similarity threshold** (0.65 default)

### 2. Visualization
- ✅ **t-SNE 2D projection** for cluster visualization
- ✅ **Interactive HTML plots** (hover to see comments)
- ✅ **Static PNG plots** (high resolution)
- ✅ **Cluster size charts**

### 3. Keyword Extraction
- ✅ **TF-IDF-based keywords** per cluster
- ✅ **Top 10 keywords** with scores
- ✅ **Exported to CSV** for analysis

### 4. Outputs Generated
- `clustered_comments_results.csv` - Full results with cluster assignments
- `cluster_summary.csv` - Cluster overviews with representatives
- `cluster_keywords.csv` - Keywords per cluster
- `cluster_visualization.html` - Interactive cluster plot
- `cluster_visualization_static.png` - Static cluster plot
- `cluster_sizes.html` - Distribution chart

## Installation

```bash
pip install pandas numpy hazm sentence-transformers hdbscan scikit-learn matplotlib seaborn plotly
```

## Usage

### Basic Version
```bash
python cluster_comments.py
```

### Enhanced Version (Recommended)
```bash
python cluster_comments_enhanced.py
```

## Configuration Parameters

You can adjust these in the script:

| Parameter | Default | Recommended Range | Effect |
|-----------|---------|-------------------|--------|
| `similarity_threshold` | 0.65 | 0.50 - 0.80 | Higher = fewer multi-labels |
| `min_cluster_size` | 3-5 | 3 - 7 | Minimum comments per cluster |
| `min_samples` | 2 | 2 - 3 | Strictness of core points |

## Example: Adjusting Parameters

```python
clusterer = PersianCommentClustererEnhanced(
    similarity_threshold=0.70,  # More strict multi-label assignment
    min_cluster_size=3          # Smaller minimum cluster size
)
```

## How It Works

### Pipeline Overview

```
Raw Comments
    ↓
[1. Preprocessing]
    - Normalize Persian chars (ک→ك, ی→ي)
    - Remove numbers & punctuation
    - Clean whitespace
    ↓
[2. Embedding Generation]
    - Use paraphrase-multilingual-mpnet-base-v2
    - Generate 768-dim semantic vectors
    - Normalize for cosine similarity
    ↓
[3. Primary Clustering (HDBSCAN)]
    - Group similar embeddings
    - Identify outliers (label = -1)
    - Calculate cluster centroids
    ↓
[4. Multi-label Assignment]
    - Calculate similarity to ALL centroids
    - Assign to multiple clusters if similarity > threshold
    - Sort by similarity score
    ↓
[5. Analysis & Export]
    - Extract representatives
    - Extract keywords (TF-IDF)
    - Generate visualizations
    - Export results
```

### Multi-label Example

A comment like:
> "مقایسه و هدفگذاری برای پیشرفت دانش آموزان"

Might be assigned to:
- Cluster 0 (Comparison) - similarity: 0.82
- Cluster 2 (Goal-setting) - similarity: 0.71
- Cluster 4 (Student Progress) - similarity: 0.67

## Troubleshooting

### Network Issues (HuggingFace down)
If you can't download the model, use a smaller alternative:

```python
# Replace this line in the code:
self.model = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')

# With one of these:
self.model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')  # Smaller, faster
# OR use local model if you've downloaded it before
```

### Too Many Small Clusters
Increase `min_cluster_size`:
```python
min_cluster_size=7  # Instead of 3
```

### Too Many Multi-labels
Increase `similarity_threshold`:
```python
similarity_threshold=0.75  # Instead of 0.65
```

### Not Enough Clusters
Decrease `min_cluster_size`:
```python
min_cluster_size=3  # Instead of 5
```

## Advanced: Using Different Embedding Models

### Option 1: ParsBERT (Persian-specific)
```python
from transformers import AutoTokenizer, AutoModel
import torch

model_name = "HooshvareLab/bert-fa-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

def get_embeddings(texts):
    inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    return outputs.last_hidden_state[:, 0, :].numpy()
```

### Option 2: Multilingual USE (Universal Sentence Encoder)
```python
import tensorflow_hub as hub

embed = hub.load("https://tfhub.dev/google/universal-sentence-encoder-multilingual/3")
embeddings = embed(texts).numpy()
```

## Expected Results (for your data)

Based on analysis of your comments, you should see approximately:

- **3-5 major clusters** (Comparison, Goal-setting, Assessment, Progress tracking, etc.)
- **5-15% outliers** (unique/off-topic comments)
- **30-40% multi-labeled** (comments in multiple groups)

## Output Interpretation

### Cluster Summary
- **Cluster 0**: Comparison & benchmarking (سکوی مقایسه ای)
- **Cluster 1**: Goal-setting (هدفگذاری)
- **Cluster 2**: Student progress tracking
- **Cluster 3**: Assessment platforms (ایستگاه جبرانی)
- **Outliers (-1)**: Unique comments, praise, off-topic

### Keywords Example
```
Cluster 0 Keywords:
  - مقایسه (0.345)
  - سکوی (0.312)
  - آزمون (0.289)
  - قبلی (0.267)
  - بعدی (0.251)
```

## Visualization

The interactive HTML plot allows you to:
- **Hover** over points to see comment text
- **Zoom** to explore dense regions
- **Pan** to navigate the space
- **Toggle** clusters on/off in legend

## Citation

If you use this in research, cite:

```
Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.
In Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing.
Association for Computational Linguistics.
```

## License

MIT License - Free to use for any purpose

## Contact & Support

For questions or improvements, check the inline code comments or adjust parameters as needed.

---

**Created:** 2025-12-01
**Version:** 1.0
**Language:** Python 3.7+
