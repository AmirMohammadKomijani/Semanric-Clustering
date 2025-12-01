# Visual Guide: How the Clustering Works

## The Big Picture

```
┌───────────────────────────────────────────────────────────────┐
│                   YOUR PERSIAN COMMENTS                       │
│  "مقایسه و هدفگذاری"                                         │
│  "سکوی مقایسه ای قبل و بعد"                                 │
│  "پیشرفت دانش آموزان"                                       │
│  ...                                                          │
└───────────────────────────────────────────────────────────────┘
                              ↓
┌───────────────────────────────────────────────────────────────┐
│              STEP 1: TEXT PREPROCESSING                       │
│  Normalize: ک→ك, ی→ي                                        │
│  Clean: Remove numbers, punctuation                           │
│  Result: "مقایسه هدفگذاری"                                   │
└───────────────────────────────────────────────────────────────┘
                              ↓
┌───────────────────────────────────────────────────────────────┐
│         STEP 2: CONVERT TO EMBEDDINGS                         │
│  Multilingual Transformer Model                               │
│  "مقایسه" → [0.23, -0.41, 0.67, ..., 0.12]  (768 numbers)   │
│  Captures MEANING not just words                              │
└───────────────────────────────────────────────────────────────┘
                              ↓
┌───────────────────────────────────────────────────────────────┐
│              STEP 3: CLUSTER SIMILAR COMMENTS                 │
│                                                               │
│      📍      📍📍                                             │
│    📍📍📍      📍        📍                                   │
│      📍                                                       │
│   Cluster 0        Cluster 1      Outlier                    │
│  (Comparison)    (Goal-setting)                               │
│                                                               │
│  HDBSCAN automatically finds natural groups                   │
└───────────────────────────────────────────────────────────────┘
                              ↓
┌───────────────────────────────────────────────────────────────┐
│         STEP 4: MULTI-LABEL ASSIGNMENT                        │
│                                                               │
│  For each comment, calculate similarity to ALL centroids:     │
│                                                               │
│     Comment X                                                 │
│        ├─── Cluster 0: 0.82 ✓ (> 0.65)                       │
│        ├─── Cluster 1: 0.73 ✓ (> 0.65)                       │
│        ├─── Cluster 2: 0.51 ✗ (< 0.65)                       │
│        └─── Cluster 3: 0.48 ✗ (< 0.65)                       │
│                                                               │
│  → Comment X belongs to Clusters 0 and 1                      │
└───────────────────────────────────────────────────────────────┘
                              ↓
┌───────────────────────────────────────────────────────────────┐
│             STEP 5: EXTRACT INSIGHTS                          │
│                                                               │
│  • Top keywords per cluster (TF-IDF)                          │
│  • Representative samples                                     │
│  • Visualizations (t-SNE 2D plot)                            │
│  • Export results to CSV                                      │
└───────────────────────────────────────────────────────────────┘
```

---

## Multi-Label Assignment Explained

### Example: Comment with Multiple Themes

**Original Comment:**
> "دانش آموز می تواند کارنامه خود را با آزمون مشابه مقایسه کند و هدفگذاری داشته باشد"

### Step-by-Step Process:

```
┌─────────────────────────────────────────────────────────┐
│ 1. Convert to Embedding                                 │
│    [0.12, -0.34, 0.56, ... ] (768 numbers)            │
└─────────────────────────────────────────────────────────┘
            ↓
┌─────────────────────────────────────────────────────────┐
│ 2. Calculate Similarity to Each Cluster Centroid       │
│                                                         │
│    Cluster 0 (Comparison):        ████████ 0.82       │
│    Cluster 1 (Goal-setting):      ███████ 0.76        │
│    Cluster 2 (Student Progress):  ██████ 0.68         │
│    Cluster 3 (Assessment):        ████ 0.54           │
│                                                         │
│    Threshold = 0.65 ─────────────────────────┐        │
└─────────────────────────────────────────────────────────┘
            ↓
┌─────────────────────────────────────────────────────────┐
│ 3. Assign to Clusters Above Threshold                  │
│                                                         │
│    ✓ Cluster 0 (0.82)  → Belongs                      │
│    ✓ Cluster 1 (0.76)  → Belongs                      │
│    ✓ Cluster 2 (0.68)  → Belongs                      │
│    ✗ Cluster 3 (0.54)  → Does not belong              │
│                                                         │
│  Result: [0, 1, 2] with scores [0.82, 0.76, 0.68]     │
└─────────────────────────────────────────────────────────┘
```

**Why This Makes Sense:**
- Keywords "مقایسه" → Cluster 0 (Comparison)
- Keywords "هدفگذاری" → Cluster 1 (Goal-setting)
- Keywords "دانش آموز" → Cluster 2 (Student Progress)

---

## Visualization Example

### t-SNE 2D Projection

Imagine your 768-dimensional embeddings projected to 2D:

```
           Y
           ↑
      10   │     📍📍📍 C0
           │   📍📍📍📍📍
           │     📍📍
       5   │                 📍📍 C1
           │                📍📍📍
           │                 📍
       0   ├──────────────────────────► X
           │    📍
           │  📍📍📍 C2            📍 (Outlier)
      -5   │    📍
           │
     -10   │        📍 (Outlier)
           │
          -10    -5     0     5    10

Legend:
📍 = Comment
C0 = Cluster 0 (Comparison)
C1 = Cluster 1 (Goal-setting)
C2 = Cluster 2 (Student Progress)
```

**Interactive Version:** Hover over each 📍 to see the comment text!

---

## Cluster Structure Example

```
PROJECT
├── Cluster 0: "Comparison & Benchmarking" (25 comments)
│   ├── Primary members: 20 comments
│   ├── Secondary members: 12 comments (also in other clusters)
│   ├── Keywords:
│   │   ├── مقایسه (0.345)
│   │   ├── سکوی (0.312)
│   │   ├── قبلی (0.289)
│   │   └── بعدی (0.267)
│   └── Representative:
│       "کارنامه خود را با آزمون مشابه مقایسه کنند"
│
├── Cluster 1: "Goal-Setting" (22 comments)
│   ├── Primary members: 18 comments
│   ├── Secondary members: 15 comments
│   ├── Keywords:
│   │   ├── هدفگذاری (0.398)
│   │   ├── برنامه ریزی (0.356)
│   │   └── پیشرفت (0.289)
│   └── Representative:
│       "هدفگذاری برای آزمونهای بعدی"
│
├── Cluster 2: "Student Progress" (20 comments)
│   ├── Primary members: 16 comments
│   ├── Secondary members: 11 comments
│   ├── Keywords:
│   │   ├── دانش آموز (0.412)
│   │   ├── پیشرفت (0.367)
│   │   └── رشد (0.298)
│   └── Representative:
│       "پیشرفت درسی دانش آموزان"
│
└── Outliers (8 comments)
    ├── "عالیه! آفرین به کانون"
    ├── "کار خیلی خوبی بوده"
    └── ...
```

---

## Similarity Calculation Visual

### How Cosine Similarity Works

```
Comment A:  →───────────────────→

Comment B:      →──────────→

Angle θ ≈ 20°
Similarity = cos(20°) ≈ 0.94
→ VERY SIMILAR


Comment A:  →───────────────────→

Comment C:         ↓
                   ↓
                   ↓

Angle θ ≈ 90°
Similarity = cos(90°) ≈ 0.00
→ NOT SIMILAR


Comment A:  →───────────────────→

Comment D:         ←──────────←

Angle θ ≈ 180°
Similarity = cos(180°) ≈ -1.00
→ OPPOSITE
```

In your case:
- **Similarity ≥ 0.65** → Assign to cluster
- **Similarity < 0.65** → Don't assign

---

## Parameter Tuning Visual

### Similarity Threshold Effect

```
Threshold = 0.50 (LOW)                Threshold = 0.80 (HIGH)
─────────────────────                 ─────────────────────

   📍📍📍                                  📍📍📍
  📍📍📍📍📍                               📍📍📍📍📍
   📍📍📍                                  📍📍📍

    ↓                                     ↓

Many comments in                      Fewer comments in
multiple clusters                     multiple clusters

📍 → [0, 1, 2, 3]                    📍 → [0]
✓ More overlap                        ✓ Clearer separation
✗ May be too broad                    ✗ May miss connections
```

### Min Cluster Size Effect

```
min_cluster_size = 3 (SMALL)          min_cluster_size = 7 (LARGE)
────────────────────────              ─────────────────────────

  📍📍   📍📍   📍📍                       📍📍📍📍📍📍
  📍     📍     📍                        📍📍📍📍📍
                                         📍📍📍
  ↓      ↓      ↓                        ↓
  C0     C1     C2                       C0

Many small clusters                    Few large clusters
✓ Detailed grouping                    ✓ Broader themes
✗ May be fragmented                    ✗ May miss nuances
```

---

## Output Files Visual Guide

```
YOUR PROJECT FOLDER
├── data_comment1.csv                  (Your input data)
│
├── cluster_comments.py                (Basic script)
├── cluster_comments_enhanced.py       (Enhanced script ⭐)
│
├── README_clustering.md               (Full documentation)
├── SOLUTION_SUMMARY.md                (This summary)
│
└── OUTPUT FILES (after running):
    ├── clustered_comments_results.csv     📊 Main results
    │   ├── Column: cleaned_comment
    │   ├── Column: primary_cluster
    │   ├── Column: all_clusters
    │   ├── Column: is_outlier
    │   └── Column: n_clusters
    │
    ├── cluster_summary.csv                📋 Summaries
    │   ├── Column: cluster_id
    │   ├── Column: size
    │   ├── Column: keywords
    │   └── Column: representative
    │
    ├── cluster_keywords.csv               🔑 Keywords
    │   ├── Column: cluster_id
    │   ├── Column: keyword
    │   └── Column: score
    │
    ├── cluster_visualization.html         🌐 Interactive plot
    │   Open in browser to explore
    │   Hover over points to see comments
    │
    ├── cluster_visualization_static.png   🖼️ Static plot
    │   High-resolution image
    │
    └── cluster_sizes.html                 📈 Size chart
        Bar chart of cluster distribution
```

---

## Expected Output Preview

### clustered_comments_results.csv

```csv
comment,cleaned_comment,primary_cluster,all_clusters,is_outlier,n_clusters
"مقایسه و هدفگذاری","مقایسه هدفگذاری",0,"C0(0.82), C1(0.73)",False,2
"دانش آموز پیشرفت","دانش آموز پیشرفت",2,"C2(0.89)",False,1
"عالیه کار خوبی","عالیه کار خوبی",-1,"C-1(0.00)",True,1
...
```

### cluster_summary.csv

```csv
cluster_id,size,keywords,representative
0,25,"مقایسه, سکوی, قبلی, بعدی","کارنامه خود را با آزمون مشابه مقایسه کنند"
1,22,"هدفگذاری, برنامه ریزی, پیشرفت","هدفگذاری برای آزمونهای بعدی"
2,20,"دانش آموز, پیشرفت, رشد","پیشرفت درسی دانش آموزان"
...
```

### cluster_keywords.csv

```csv
cluster_id,keyword,score
0,مقایسه,0.345
0,سکوی,0.312
0,قبلی,0.289
1,هدفگذاری,0.398
1,برنامه ریزی,0.356
...
```

---

## Troubleshooting Flowchart

```
┌─────────────────────────────────┐
│  Run the script                 │
└─────────────────────────────────┘
              ↓
         [Success?]
              ├─ Yes → ✓ Check outputs
              │
              └─ No
                 ↓
         [Error Type?]
              ├─ Network Error
              │   └→ Solution: Use smaller model or local cache
              │
              ├─ Memory Error
              │   └→ Solution: Reduce batch_size
              │
              ├─ Too many clusters
              │   └→ Solution: Increase min_cluster_size
              │
              ├─ Too many multi-labels
              │   └→ Solution: Increase similarity_threshold
              │
              └─ Other
                  └→ Check error message, review logs
```

---

## Performance Timeline

```
  0s ─────────────────────────────────────────────────────────→ 60s
  │
  ├─ 0-5s:   Loading model (one-time, cached after first run)
  │
  ├─ 5-10s:  Preprocessing 100 comments
  │          ████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░
  │
  ├─ 10-20s: Generating embeddings
  │          ██████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░
  │
  ├─ 20-25s: HDBSCAN clustering
  │          ██████████████░░░░░░░░░░░░░░░░░░░░░░░░
  │
  ├─ 25-30s: Multi-label assignment
  │          ████████████████░░░░░░░░░░░░░░░░░░░░░░
  │
  ├─ 30-40s: Keyword extraction
  │          ███████████████████░░░░░░░░░░░░░░░░░░░
  │
  └─ 40-60s: Visualizations & exports
             ████████████████████████████████░░░░░░

Total: ~1 minute for 100 comments
```

---

## Summary: What You Get

```
┌──────────────────────────────────────────────────────┐
│ INPUT: 100 Persian comments (unorganized)           │
│ "مقایسه و هدفگذاری"                                 │
│ "سکوی مقایسه ای"                                    │
│ "پیشرفت دانش آموزان"                                │
│ ...                                                  │
└──────────────────────────────────────────────────────┘
                        ↓
             [MAGIC CLUSTERING ALGORITHM]
                        ↓
┌──────────────────────────────────────────────────────┐
│ OUTPUT: Organized into meaningful groups            │
│                                                      │
│ 📁 Cluster 0: Comparison (25 comments)             │
│ 📁 Cluster 1: Goal-setting (22 comments)           │
│ 📁 Cluster 2: Student Progress (20 comments)       │
│ 📁 Cluster 3: Assessment (18 comments)             │
│ 📁 Outliers (8 comments)                           │
│                                                      │
│ + Multi-label assignments                           │
│ + Keywords per cluster                              │
│ + Interactive visualization                         │
│ + Export files (CSV, HTML, PNG)                    │
└──────────────────────────────────────────────────────┘
```

---

**Ready to run! Check the main files:**
- [cluster_comments_enhanced.py](cluster_comments_enhanced.py) - The complete solution
- [SOLUTION_SUMMARY.md](SOLUTION_SUMMARY.md) - Detailed documentation
- [README_clustering.md](README_clustering.md) - Usage guide

**Just run:** `python cluster_comments_enhanced.py`
