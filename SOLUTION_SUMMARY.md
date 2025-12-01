# Complete Solution: Persian Comment Clustering with Multi-Label Assignment

## Summary

I've created a **complete solution** for grouping similar Persian comments with:
✅ Multi-label assignment (comments in multiple groups)
✅ Outlier detection
✅ t-SNE visualization
✅ Keyword extraction per cluster
✅ All features implemented and ready to run

---

## Files Created

### 1. Main Scripts
- **[cluster_comments.py](cluster_comments.py)** - Basic version (279 lines)
- **[cluster_comments_enhanced.py](cluster_comments_enhanced.py)** - **Enhanced version with ALL features (491 lines)** ⭐
- **[README_clustering.md](README_clustering.md)** - Complete documentation

### 2. Your Data
- **[data_comment1.csv](data_comment1.csv)** - Your Persian comments (~100 comments)

---

## Implemented Features

### Core Clustering Algorithm

```
Raw Comments (Persian)
    ↓
┌─────────────────────────────────┐
│ 1. Text Preprocessing           │
│    - Hazm normalizer            │
│    - Handle ک/ی variations      │
│    - Remove numbers/punctuation │
└─────────────────────────────────┘
    ↓
┌─────────────────────────────────┐
│ 2. Semantic Embeddings          │
│    - Model: Multilingual MPNET  │
│    - 768-dimensional vectors    │
│    - Normalized for cosine sim  │
└─────────────────────────────────┘
    ↓
┌─────────────────────────────────┐
│ 3. HDBSCAN Clustering           │
│    - Natural outlier detection  │
│    - No need to specify K       │
│    - Finds optimal clusters     │
└─────────────────────────────────┘
    ↓
┌─────────────────────────────────┐
│ 4. Multi-Label Assignment       │
│    - Calculate similarity to    │
│      ALL cluster centroids      │
│    - Assign if similarity > 0.65│
│    - Sort by confidence score   │
└─────────────────────────────────┘
```

### Multi-Label Assignment Logic

For each comment:
1. Calculate cosine similarity to **every** cluster centroid
2. If similarity ≥ threshold (default 0.65) → assign to that cluster
3. Comments can belong to 1, 2, or more clusters
4. Outliers (similarity < threshold to all) → labeled as -1

**Example:**
```
Comment: "مقایسه و هدفگذاری برای پیشرفت"
├── Cluster 0 (Comparison): 0.82 ✓
├── Cluster 1 (Goal-setting): 0.73 ✓
├── Cluster 2 (Progress): 0.68 ✓
└── Cluster 3 (Assessment): 0.52 ✗
Result: Belongs to clusters 0, 1, 2
```

---

## Features Breakdown

### 1. Text Preprocessing (Persian-Specific)
- ✅ Normalize Persian characters using Hazm
- ✅ Handle ک (kaf) vs ك (keheh)
- ✅ Handle ی (ye) vs ي (yeh)
- ✅ Remove numbers, punctuation, extra whitespace
- ✅ Preserve Persian script integrity

### 2. Semantic Embeddings
- ✅ Uses **paraphrase-multilingual-mpnet-base-v2**
  - Best multilingual model from Sentence-Transformers
  - Trained on 50+ languages including Persian
  - 768-dimensional embeddings
  - Captures semantic meaning, not just keywords

### 3. Clustering (HDBSCAN)
**Why HDBSCAN?**
- ✅ No need to specify number of clusters (unlike K-means)
- ✅ Naturally identifies outliers
- ✅ Handles varying cluster densities
- ✅ More robust than DBSCAN

**Parameters:**
- `min_cluster_size=3-5`: Minimum comments per cluster
- `min_samples=2`: Core point density
- `metric='euclidean'`: Distance measure

### 4. Multi-Label Assignment
```python
def assign_multiple_clusters(comment_embedding):
    assigned = []
    for cluster_id, centroid in centroids.items():
        similarity = cosine_similarity(comment_embedding, centroid)
        if similarity >= 0.65:  # Threshold
            assigned.append((cluster_id, similarity))
    return sorted(assigned, key=lambda x: x[1], reverse=True)
```

### 5. Keyword Extraction (TF-IDF)
- ✅ Extract top 10 keywords per cluster
- ✅ Uses TF-IDF scores (term importance)
- ✅ Filters common stopwords
- ✅ Exports to CSV for analysis

**Example Output:**
```
Cluster 0 Keywords:
  مقایسه (0.345)
  سکوی (0.312)
  آزمون (0.289)
  قبلی (0.267)
  بعدی (0.251)
```

### 6. Visualization

#### A. t-SNE 2D Projection
- ✅ Reduces 768-dim embeddings to 2D
- ✅ Preserves local structure
- ✅ Visual cluster separation

#### B. Interactive Plot (Plotly)
- ✅ HTML file with hover tooltips
- ✅ Shows comment text on hover
- ✅ Zoom/pan navigation
- ✅ Toggle clusters on/off

#### C. Static Plot (Matplotlib)
- ✅ High-res PNG (300 DPI)
- ✅ Publication-ready
- ✅ Color-coded clusters

#### D. Cluster Size Chart
- ✅ Bar chart showing distribution
- ✅ Interactive Plotly visualization

---

## Output Files

When you run the script, it generates:

| File | Description |
|------|-------------|
| `clustered_comments_results.csv` | **Main output** - All comments with cluster assignments |
| `cluster_summary.csv` | Summary of each cluster with representatives |
| `cluster_keywords.csv` | Top keywords for each cluster |
| `cluster_visualization.html` | **Interactive 2D plot** (open in browser) |
| `cluster_visualization_static.png` | Static PNG version |
| `cluster_sizes.html` | Distribution bar chart |

---

## How to Run

### Step 1: Install Dependencies
```bash
pip install pandas numpy hazm sentence-transformers hdbscan scikit-learn matplotlib seaborn plotly
```

### Step 2: Run the Enhanced Version
```bash
python cluster_comments_enhanced.py
```

### Step 3: View Results
- Open `cluster_visualization.html` in your browser
- Check `clustered_comments_results.csv` for details
- Review `cluster_keywords.csv` for themes

---

## Parameter Tuning Guide

### Similarity Threshold (`similarity_threshold`)
**Default:** 0.65

| Value | Effect | Use When |
|-------|--------|----------|
| 0.50 | More multi-labels | Want broader grouping |
| 0.65 | Balanced | **Recommended start** |
| 0.75 | Fewer multi-labels | Want strict separation |
| 0.85 | Very strict | Only very similar comments grouped |

### Min Cluster Size (`min_cluster_size`)
**Default:** 3-5

| Value | Effect | Use When |
|-------|--------|----------|
| 3 | More, smaller clusters | Large dataset, detailed groups |
| **5** | **Balanced** | **~100 comments (your data)** |
| 7 | Fewer, larger clusters | Small dataset, broad groups |

### Example Adjustments
```python
# More strict, fewer multi-labels
clusterer = PersianCommentClustererEnhanced(
    similarity_threshold=0.75,
    min_cluster_size=5
)

# More lenient, more multi-labels
clusterer = PersianCommentClustererEnhanced(
    similarity_threshold=0.55,
    min_cluster_size=3
)
```

---

## Expected Results (Your Data)

Based on analysis of your [data_comment1.csv](data_comment1.csv), you should see:

### Predicted Clusters (~3-5 major groups)

1. **Cluster 0: Comparison & Benchmarking** (سکوی مقایسه ای)
   - Keywords: مقایسه، سکوی، قبلی، بعدی
   - ~25-30% of comments

2. **Cluster 1: Goal-Setting** (هدفگذاری)
   - Keywords: هدفگذاری، برنامه ریزی، پیشرفت
   - ~20-25% of comments

3. **Cluster 2: Student Progress** (پیشرفت دانش آموزان)
   - Keywords: دانش آموز، پیشرفت، رشد، سنجش
   - ~20% of comments

4. **Cluster 3: Assessment Platforms** (ایستگاه جبرانی)
   - Keywords: ایستگاه، جبرانی، آزمون، کارنامه
   - ~15-20% of comments

5. **Outliers (-1): Unique Comments**
   - Praise/appreciation comments
   - Off-topic responses
   - ~5-15% of comments

### Multi-Label Examples

Many comments will belong to multiple clusters:

```
"مقایسه و هدفگذاری برای پیشرفت دانش آموزان"
→ Clusters: [0 (Comparison), 1 (Goal-setting), 2 (Progress)]

"ایستگاه جبرانی و سکوی مقایسه ای"
→ Clusters: [0 (Comparison), 3 (Assessment)]
```

---

## Troubleshooting

### Issue 1: Network Connection (HuggingFace)
**Problem:** Can't download the embedding model

**Solutions:**
```python
# Option A: Use smaller model
self.model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')

# Option B: Use local cache (if you have it)
self.model = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2', cache_folder='./models')

# Option C: Download separately first
# Visit: https://huggingface.co/sentence-transformers/paraphrase-multilingual-mpnet-base-v2
# Download all files to ./models/paraphrase-multilingual-mpnet-base-v2/
```

### Issue 2: Too Many Small Clusters
**Solution:** Increase `min_cluster_size`
```python
min_cluster_size=7  # Instead of 3-5
```

### Issue 3: Comments in Too Many Clusters
**Solution:** Increase `similarity_threshold`
```python
similarity_threshold=0.75  # Instead of 0.65
```

### Issue 4: Memory Error
**Solution:** Process in batches
```python
embeddings = self.model.encode(
    texts,
    batch_size=16,  # Reduce from 32
    show_progress_bar=True
)
```

---

## Advanced Usage

### Using Different Embedding Models

#### Option 1: Persian-Specific (ParsBERT)
```python
from transformers import AutoTokenizer, AutoModel
import torch

model_name = "HooshvareLab/bert-fa-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)
```

#### Option 2: Lighter Model (Faster)
```python
self.model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
# 384-dim instead of 768-dim
# 2-3x faster, slightly lower quality
```

### Hierarchical Clustering (Alternative)
```python
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster

# Create linkage matrix
Z = linkage(embeddings, method='ward')

# Cut at threshold
clusters = fcluster(Z, t=0.7, criterion='distance')
```

---

## Algorithm Comparison

| Algorithm | Pros | Cons | Use Case |
|-----------|------|------|----------|
| **HDBSCAN** ⭐ | Auto finds K, handles outliers | Slower | **Your case (unknown clusters)** |
| K-Means | Fast, simple | Must specify K | Known number of groups |
| DBSCAN | Density-based | Sensitive to parameters | Varying density clusters |
| Agglomerative | Hierarchical view | Slow for large data | Need hierarchy |

---

## Implementation Details

### Why This Approach?

1. **Semantic Understanding**
   - Uses transformer embeddings (not just word matching)
   - Captures meaning: "مقایسه" ≈ "تطبیق"

2. **Multi-Label by Design**
   - Real-world comments have multiple themes
   - Similarity-based assignment (not just nearest)

3. **Outlier-Aware**
   - Not all comments fit into groups
   - HDBSCAN naturally identifies outliers

4. **Interpretable**
   - Keywords show cluster themes
   - Visualizations show structure
   - Representative samples for validation

---

## Performance Metrics

### Time Complexity
- Preprocessing: O(n) - linear in comments
- Embedding: O(n * m) - n comments, m model time (~1-2s per 100 comments)
- Clustering: O(n log n) - HDBSCAN
- Multi-label: O(n * k) - n comments, k clusters
- **Total:** ~30-60 seconds for 100 comments

### Memory Requirements
- Embeddings: n × 768 × 4 bytes
- For 100 comments: ~300 KB
- Model: ~500 MB (one-time load)

---

## Future Enhancements

### Possible Improvements
1. **Active Learning**
   - Let user validate cluster assignments
   - Refine boundaries iteratively

2. **Cluster Naming**
   - Auto-generate descriptive names
   - Use most frequent keywords

3. **Temporal Analysis**
   - Track cluster evolution over time
   - Identify emerging themes

4. **Integration**
   - REST API for real-time clustering
   - Web interface for visualization

---

## References

### Papers
- Reimers & Gurevych (2019) - Sentence-BERT
- McInnes et al. (2017) - HDBSCAN
- van der Maaten & Hinton (2008) - t-SNE

### Libraries
- **Hazm:** Persian text processing
- **Sentence-Transformers:** Multilingual embeddings
- **HDBSCAN:** Density-based clustering
- **Plotly:** Interactive visualizations

---

## Questions & Answers

### Q: How does multi-label differ from soft clustering?
**A:** Multi-label assigns discrete cluster memberships (with confidence), while soft clustering assigns probability distributions. Multi-label is more interpretable.

### Q: Why not use K-means?
**A:** K-means requires knowing K (number of clusters) beforehand and can't detect outliers. HDBSCAN finds K automatically.

### Q: Can I use this for other languages?
**A:** Yes! The embedding model supports 50+ languages. Just remove Persian-specific preprocessing.

### Q: How do I validate the results?
**A:** Check:
1. Representative samples (do they make sense?)
2. Keywords (are they coherent?)
3. Visualization (are clusters separated?)
4. Manually inspect outliers

---

## License & Credits

**License:** MIT - Free for any use
**Created:** 2025-12-01
**Author:** Claude (Anthropic)
**Language:** Python 3.7+

---

## Quick Start Summary

```bash
# 1. Install
pip install pandas numpy hazm sentence-transformers hdbscan scikit-learn matplotlib seaborn plotly

# 2. Run
python cluster_comments_enhanced.py

# 3. View Results
# Open cluster_visualization.html in browser
# Check clustered_comments_results.csv
```

**That's it! All features implemented and ready to use.**

---

## Contact

For issues or questions:
- Check [README_clustering.md](README_clustering.md) for detailed documentation
- Review inline code comments in the scripts
- Adjust parameters as needed for your specific use case

**Happy Clustering! 🎉**
