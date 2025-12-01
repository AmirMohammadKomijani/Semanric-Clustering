"""
Persian Comment Clustering - ENHANCED VERSION
With visualization, keyword extraction, and multi-label assignment
"""

import pandas as pd
import numpy as np
from hazm import Normalizer
import re
from sentence_transformers import SentenceTransformer
import hdbscan
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.manifold import TSNE
from sklearn.feature_extraction.text import TfidfVectorizer
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
import warnings
warnings.filterwarnings('ignore')


class PersianCommentClustererEnhanced:
    """
    Enhanced Persian comment clusterer with:
    - Multi-label assignment
    - Outlier detection
    - t-SNE visualization
    - Keyword extraction per cluster
    - Interactive plots
    """

    def __init__(self, similarity_threshold=0.65, min_cluster_size=5):
        self.normalizer = Normalizer()
        self.similarity_threshold = similarity_threshold
        self.min_cluster_size = min_cluster_size
        self.model = None
        self.embeddings = None
        self.cluster_labels = None
        self.centroids = {}

    def preprocess_text(self, text):
        """Normalize and clean Persian text"""
        if pd.isna(text):
            return ""

        # Normalize Persian characters
        text = self.normalizer.normalize(str(text))

        # Remove numbers and special characters
        text = re.sub(r'[0-9]+', '', text)
        text = re.sub(r'[^\w\s]', ' ', text)

        # Remove extra whitespace
        text = ' '.join(text.split())

        return text.strip()

    def generate_embeddings(self, texts):
        """Generate semantic embeddings using multilingual transformer"""
        print("Loading embedding model...")
        self.model = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')

        print(f"Generating embeddings for {len(texts)} comments...")
        self.embeddings = self.model.encode(
            texts,
            show_progress_bar=True,
            batch_size=32,
            normalize_embeddings=True
        )

        return self.embeddings

    def cluster_with_hdbscan(self):
        """Primary clustering using HDBSCAN"""
        print("Clustering comments...")

        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=self.min_cluster_size,
            min_samples=2,
            metric='euclidean',
            cluster_selection_method='eom',
            prediction_data=True
        )

        self.cluster_labels = clusterer.fit_predict(self.embeddings)

        # Calculate cluster centroids
        unique_clusters = set(self.cluster_labels) - {-1}
        for cluster_id in unique_clusters:
            mask = self.cluster_labels == cluster_id
            self.centroids[cluster_id] = self.embeddings[mask].mean(axis=0)

        n_clusters = len(unique_clusters)
        n_outliers = np.sum(self.cluster_labels == -1)
        print(f"Found {n_clusters} clusters and {n_outliers} outliers")

        return self.cluster_labels

    def assign_multiple_clusters(self):
        """Assign each comment to multiple clusters based on similarity"""
        print(f"Assigning multiple clusters (threshold: {self.similarity_threshold})...")

        multi_labels = []

        for i, emb in enumerate(self.embeddings):
            assigned_clusters = []

            for cluster_id, centroid in self.centroids.items():
                similarity = cosine_similarity([emb], [centroid])[0][0]

                if similarity >= self.similarity_threshold:
                    assigned_clusters.append((cluster_id, float(similarity)))

            assigned_clusters.sort(key=lambda x: x[1], reverse=True)

            if not assigned_clusters:
                if self.cluster_labels[i] == -1:
                    assigned_clusters = [(-1, 0.0)]
                else:
                    primary = self.cluster_labels[i]
                    if primary in self.centroids:
                        sim = cosine_similarity([emb], [self.centroids[primary]])[0][0]
                        assigned_clusters = [(primary, float(sim))]

            multi_labels.append(assigned_clusters)

        return multi_labels

    def get_cluster_representatives(self, texts, n_samples=3):
        """Get representative comments from each cluster"""
        representatives = {}

        for cluster_id, centroid in self.centroids.items():
            mask = self.cluster_labels == cluster_id
            cluster_embeddings = self.embeddings[mask]
            cluster_texts = [texts[i] for i, m in enumerate(mask) if m]

            similarities = cosine_similarity(cluster_embeddings, [centroid]).flatten()
            top_indices = np.argsort(similarities)[-n_samples:][::-1]
            representatives[cluster_id] = [
                (cluster_texts[i], float(similarities[i]))
                for i in top_indices
            ]

        return representatives

    def extract_cluster_keywords(self, texts, n_keywords=10):
        """Extract top keywords for each cluster using TF-IDF"""
        print("Extracting keywords per cluster...")

        cluster_keywords = {}

        for cluster_id in sorted(self.centroids.keys()):
            mask = self.cluster_labels == cluster_id
            cluster_texts = [texts[i] for i, m in enumerate(mask) if m]

            if len(cluster_texts) < 2:
                cluster_keywords[cluster_id] = []
                continue

            try:
                vectorizer = TfidfVectorizer(
                    max_features=n_keywords,
                    token_pattern=r'\b\w+\b'
                )
                tfidf_matrix = vectorizer.fit_transform(cluster_texts)
                feature_names = vectorizer.get_feature_names_out()

                # Get average TF-IDF scores
                avg_scores = np.array(tfidf_matrix.mean(axis=0)).flatten()
                top_indices = avg_scores.argsort()[-n_keywords:][::-1]

                keywords = [(feature_names[i], float(avg_scores[i]))
                           for i in top_indices if avg_scores[i] > 0]
                cluster_keywords[cluster_id] = keywords
            except:
                cluster_keywords[cluster_id] = []

        return cluster_keywords

    def visualize_clusters_tsne(self, texts, output_file='cluster_visualization.html'):
        """Create t-SNE visualization of clusters"""
        print("Creating t-SNE visualization...")

        # Apply t-SNE
        tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(texts)-1))
        embeddings_2d = tsne.fit_transform(self.embeddings)

        # Prepare data for plotting
        plot_df = pd.DataFrame({
            'x': embeddings_2d[:, 0],
            'y': embeddings_2d[:, 1],
            'cluster': [str(c) if c != -1 else 'Outlier' for c in self.cluster_labels],
            'text': [t[:100] + '...' if len(t) > 100 else t for t in texts]
        })

        # Create interactive plot with plotly
        fig = px.scatter(
            plot_df,
            x='x',
            y='y',
            color='cluster',
            hover_data=['text'],
            title='Persian Comments Clustering (t-SNE Visualization)',
            labels={'cluster': 'Cluster', 'x': 't-SNE Dimension 1', 'y': 't-SNE Dimension 2'},
            color_discrete_sequence=px.colors.qualitative.Set3
        )

        fig.update_traces(marker=dict(size=10, line=dict(width=0.5, color='DarkSlateGrey')))
        fig.update_layout(
            width=1200,
            height=800,
            font=dict(size=12),
            hoverlabel=dict(font_size=11)
        )

        fig.write_html(output_file)
        print(f"Interactive visualization saved: {output_file}")

        # Also create static matplotlib version
        plt.figure(figsize=(14, 10))

        unique_clusters = sorted(set(self.cluster_labels))
        colors = plt.cm.Set3(np.linspace(0, 1, len(unique_clusters)))

        for idx, cluster_id in enumerate(unique_clusters):
            mask = self.cluster_labels == cluster_id
            label = f'Cluster {cluster_id}' if cluster_id != -1 else 'Outliers'
            plt.scatter(
                embeddings_2d[mask, 0],
                embeddings_2d[mask, 1],
                c=[colors[idx]],
                label=label,
                alpha=0.7,
                s=100,
                edgecolors='black',
                linewidths=0.5
            )

        plt.title('Persian Comments Clustering (t-SNE)', fontsize=16, pad=20)
        plt.xlabel('t-SNE Dimension 1', fontsize=12)
        plt.ylabel('t-SNE Dimension 2', fontsize=12)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        static_file = output_file.replace('.html', '_static.png')
        plt.savefig(static_file, dpi=300, bbox_inches='tight')
        print(f"Static visualization saved: {static_file}")
        plt.close()

    def create_cluster_size_chart(self, output_file='cluster_sizes.html'):
        """Create bar chart showing cluster sizes"""
        print("Creating cluster size visualization...")

        cluster_counts = pd.Series(self.cluster_labels).value_counts().sort_index()

        plot_df = pd.DataFrame({
            'Cluster': [f'Cluster {c}' if c != -1 else 'Outliers' for c in cluster_counts.index],
            'Count': cluster_counts.values
        })

        fig = px.bar(
            plot_df,
            x='Cluster',
            y='Count',
            title='Comment Distribution Across Clusters',
            color='Count',
            color_continuous_scale='Viridis',
            text='Count'
        )

        fig.update_traces(textposition='outside')
        fig.update_layout(
            width=1000,
            height=600,
            xaxis_tickangle=-45,
            font=dict(size=12)
        )

        fig.write_html(output_file)
        print(f"Cluster size chart saved: {output_file}")

    def fit_predict(self, texts):
        """Main pipeline"""
        print("Preprocessing texts...")
        cleaned_texts = [self.preprocess_text(t) for t in texts]

        self.generate_embeddings(cleaned_texts)
        self.cluster_with_hdbscan()
        multi_labels = self.assign_multiple_clusters()

        return multi_labels, cleaned_texts


def analyze_and_export(df, clusterer, multi_labels, cleaned_texts):
    """Analyze results and create comprehensive outputs"""

    df['cleaned_comment'] = cleaned_texts
    df['primary_cluster'] = clusterer.cluster_labels
    df['all_clusters'] = [
        ', '.join([f"C{c}({s:.2f})" for c, s in labels])
        for labels in multi_labels
    ]
    df['is_outlier'] = df['primary_cluster'] == -1
    df['n_clusters'] = [len(labels) for labels in multi_labels]

    # Get representatives and keywords
    representatives = clusterer.get_cluster_representatives(cleaned_texts, n_samples=5)
    keywords = clusterer.extract_cluster_keywords(cleaned_texts, n_keywords=10)

    print("\n" + "="*80)
    print("CLUSTERING RESULTS")
    print("="*80)

    # Print cluster summaries
    for cluster_id in sorted(clusterer.centroids.keys()):
        cluster_df = df[df['primary_cluster'] == cluster_id]
        print(f"\n{'='*80}")
        print(f"CLUSTER {cluster_id} ({len(cluster_df)} comments)")
        print("="*80)

        print("\nTop Keywords:")
        if keywords[cluster_id]:
            for word, score in keywords[cluster_id][:10]:
                print(f"  - {word} ({score:.3f})")
        else:
            print("  (No keywords extracted)")

        print("\nRepresentative Comments:")
        for i, (text, sim) in enumerate(representatives[cluster_id], 1):
            print(f"  {i}. [{sim:.2f}] {text[:120]}...")

        multi_count = sum(1 for labels in multi_labels if any(c == cluster_id for c, _ in labels))
        if multi_count > len(cluster_df):
            print(f"\nℹ️  {multi_count - len(cluster_df)} additional comments share this cluster")

    # Print outliers
    outliers = df[df['is_outlier']]
    if len(outliers) > 0:
        print(f"\n{'='*80}")
        print(f"OUTLIERS ({len(outliers)} comments)")
        print("="*80)
        for i, (idx, row) in enumerate(outliers.head(15).iterrows(), 1):
            print(f"  {i}. {row['cleaned_comment'][:120]}...")

    # Export results
    print("\n" + "="*80)
    print("EXPORTING RESULTS")
    print("="*80)

    # Export full results
    output_file = 'clustered_comments_results.csv'
    df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"✓ Full results: {output_file}")

    # Export cluster summaries
    summary_data = []
    for cluster_id in sorted(clusterer.centroids.keys()):
        cluster_df = df[df['primary_cluster'] == cluster_id]
        summary_data.append({
            'cluster_id': cluster_id,
            'size': len(cluster_df),
            'keywords': ', '.join([w for w, _ in keywords[cluster_id][:5]]),
            'representative': representatives[cluster_id][0][0][:150]
        })

    summary_df = pd.DataFrame(summary_data)
    summary_file = 'cluster_summary.csv'
    summary_df.to_csv(summary_file, index=False, encoding='utf-8-sig')
    print(f"✓ Cluster summary: {summary_file}")

    # Export keywords
    keywords_data = []
    for cluster_id, kw_list in keywords.items():
        for word, score in kw_list:
            keywords_data.append({
                'cluster_id': cluster_id,
                'keyword': word,
                'score': score
            })

    if keywords_data:
        keywords_df = pd.DataFrame(keywords_data)
        keywords_file = 'cluster_keywords.csv'
        keywords_df.to_csv(keywords_file, index=False, encoding='utf-8-sig')
        print(f"✓ Keywords: {keywords_file}")

    # Create visualizations
    clusterer.visualize_clusters_tsne(cleaned_texts)
    clusterer.create_cluster_size_chart()

    # Statistics
    print("\n" + "="*80)
    print("STATISTICS")
    print("="*80)
    print(f"Total comments: {len(df)}")
    print(f"Clusters found: {len(clusterer.centroids)}")
    print(f"Outliers: {sum(df['is_outlier'])} ({100*sum(df['is_outlier'])/len(df):.1f}%)")
    print(f"Avg clusters per comment: {df['n_clusters'].mean():.2f}")
    print(f"Comments in multiple clusters: {sum(df['n_clusters'] > 1)} ({100*sum(df['n_clusters'] > 1)/len(df):.1f}%)")
    print(f"Max clusters per comment: {df['n_clusters'].max()}")


def main():
    """Main execution"""
    print("="*80)
    print("PERSIAN COMMENT CLUSTERING - ENHANCED VERSION")
    print("="*80)

    # Load data
    print("\nLoading data...")
    df = pd.read_csv('data_comment1.csv', encoding='utf-8')
    print(f"Loaded {len(df)} comments")

    # Initialize clusterer with optimized parameters
    clusterer = PersianCommentClustererEnhanced(
        similarity_threshold=0.65,  # Adjust: 0.5-0.8
        min_cluster_size=3          # Adjust: 3-7 for ~100 comments
    )

    # Run clustering
    multi_labels, cleaned_texts = clusterer.fit_predict(df['comment'].tolist())

    # Analyze and export
    analyze_and_export(df, clusterer, multi_labels, cleaned_texts)

    print("\n" + "="*80)
    print("✓ ALL DONE! Check the output files:")
    print("  - clustered_comments_results.csv (full data)")
    print("  - cluster_summary.csv (summaries)")
    print("  - cluster_keywords.csv (keywords)")
    print("  - cluster_visualization.html (interactive plot)")
    print("  - cluster_visualization_static.png (static plot)")
    print("  - cluster_sizes.html (size chart)")
    print("="*80)


if __name__ == "__main__":
    main()
