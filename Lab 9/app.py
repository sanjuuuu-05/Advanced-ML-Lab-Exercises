# Lab 9 - Evaluation of Clustering Quality (Streamlit app)
# Run with:  streamlit run Sanjay_R_A_555_AML_Lab9_app.py

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, silhouette_samples, davies_bouldin_score, calinski_harabasz_score

st.set_page_config(page_title="Lab 9 - Clustering Quality", layout="wide")
st.title("Lab 9: Evaluation of Clustering Quality")
st.write("Dataset: Wine (scikit-learn) - 178 wines, 13 chemical features")

# ---------------- sidebar ----------------
st.sidebar.header("Settings")
max_k = st.sidebar.slider("Maximum K to test", 4, 12, 10)
chosen_k = st.sidebar.slider("K for the final K-Means", 2, 8, 3)
hopkins_trials = st.sidebar.slider("Hopkins trials (averaged)", 1, 20, 10)

# ---------------- step 1: load ----------------
st.header("1. Load the dataset")
data = load_wine()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target
st.write("Shape (rows, columns):", df.shape)
st.dataframe(df.head())
st.write("Statistics")
st.dataframe(df.describe())


st.subheader("Explore the data (EDA)")
eda_df = df.drop(columns=['target'])

fig_h = plt.figure(figsize=(6, 5))
sns.heatmap(eda_df.corr(), annot=True, fmt='.1f', cmap='coolwarm', annot_kws={'size': 6})
plt.title('Correlation heatmap')
st.pyplot(fig_h)

feature = st.selectbox("Histogram of a feature", list(eda_df.columns))
fig_hist = px.histogram(eda_df, x=feature, nbins=25, marginal='box', title='Distribution of ' + feature)
st.plotly_chart(fig_hist)

# ---------------- step 2: preprocessing ----------------
st.header("2. Preprocessing")
st.write("Missing values:", int(df.isnull().sum().sum()))
df = df.fillna(df.mean())
labels_true = df['target']
X = df.drop(columns=['target'])            # label is not a feature
st.write("Dropped the 'target' column. Features used:", X.shape[1])
X_scaled = StandardScaler().fit_transform(X)
st.write("Features standardized with StandardScaler (mean 0, std 1).")


fig_b = plt.figure(figsize=(14, 6))
plt.subplot(1, 2, 1)
sns.boxplot(data=X, orient='h')
plt.title('Before scaling')
plt.subplot(1, 2, 2)
sns.boxplot(data=pd.DataFrame(X_scaled, columns=X.columns), orient='h')
plt.title('After StandardScaler')
plt.tight_layout()
st.pyplot(fig_b)

# ---------------- step 3: hopkins ----------------
st.header("3. Clustering tendency - Hopkins Statistic")
np.random.seed(42)
n = X_scaled.shape[0]
d = X_scaled.shape[1]
m = int(0.2 * n)
nn = NearestNeighbors(n_neighbors=2).fit(X_scaled)
hopkins_list = []
for i in range(hopkins_trials):
    idx = np.random.choice(n, m, replace=False)
    real_points = X_scaled[idx]
    fake_points = np.random.uniform(X_scaled.min(axis=0), X_scaled.max(axis=0), size=(m, d))
    w = nn.kneighbors(real_points)[0][:, 1]
    u = nn.kneighbors(fake_points, n_neighbors=1)[0][:, 0]
    hopkins_list.append(u.sum() / (u.sum() + w.sum()))
hopkins = np.mean(hopkins_list)
st.metric("Hopkins Statistic", round(hopkins, 3))
if hopkins > 0.7:
    st.success("H > 0.7: the data has a clustering tendency - suitable for clustering.")
elif hopkins > 0.5:
    st.warning("0.5 < H <= 0.7: weak clustering tendency.")
else:
    st.error("H <= 0.5: data looks random - clustering is not meaningful.")
st.caption("H near 1 = clustered, near 0.5 = random, near 0 = evenly spread.")


fig_hop = plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.bar(range(1, len(hopkins_list) + 1), hopkins_list, color='teal')
plt.axhline(0.5, color='red', linestyle='--', label='Random data (0.5)')
plt.axhline(0.7, color='green', linestyle='--', label='Clusterable (0.7)')
plt.xlabel('Trial')
plt.ylabel('Hopkins Statistic')
plt.title('Hopkins in every trial')
plt.legend()
plt.subplot(1, 2, 2)
sns.histplot(w, color='blue', label='w: real -> nearest real', kde=True)
sns.histplot(u, color='orange', label='u: random -> nearest real', kde=True)
plt.xlabel('Distance')
plt.title('Distances in the last trial')
plt.legend()
plt.tight_layout()
st.pyplot(fig_hop)
st.caption("Blue distances (w) smaller than orange (u) = real points have close neighbours = data is clumped.")

# ---------------- step 4: elbow + silhouette ----------------
st.header("4. Optimal number of clusters")
K_values = list(range(2, max_k + 1))
wcss = []
sil_scores = []
for k in K_values:
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    lab = km.fit_predict(X_scaled)
    wcss.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, lab))

fig1 = plt.figure(figsize=(11, 4))
plt.subplot(1, 2, 1)
plt.plot(K_values, wcss, 'bo-')
plt.xlabel('Number of clusters (K)')
plt.ylabel('WCSS')
plt.title('Elbow Method')
plt.grid(True)
plt.subplot(1, 2, 2)
plt.plot(K_values, sil_scores, 'ro-')
plt.xlabel('Number of clusters (K)')
plt.ylabel('Silhouette score')
plt.title('Silhouette Score vs K')
plt.grid(True)
plt.tight_layout()
st.pyplot(fig1)

best_k = K_values[int(np.argmax(sil_scores))]
st.success("Optimal K by highest Silhouette score: " + str(best_k))


st.subheader("Silhouette plot of every point")
fig_s = plt.figure(figsize=(15, 4))
for i, k in enumerate([2, 3, 4]):
    lab = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X_scaled)
    sample_sil = silhouette_samples(X_scaled, lab)
    plt.subplot(1, 3, i + 1)
    y_start = 0
    for cluster in range(k):
        values = np.sort(sample_sil[lab == cluster])
        plt.fill_betweenx(np.arange(y_start, y_start + len(values)), 0, values)
        plt.text(-0.15, y_start + len(values) / 2, str(cluster))
        y_start = y_start + len(values) + 5
    plt.xlim(-0.2, 0.6)
    plt.axvline(sample_sil.mean(), color='red', linestyle='--')
    plt.xlabel('Silhouette value')
    plt.title('K = ' + str(k) + ' (average ' + str(round(sample_sil.mean(), 2)) + ')')
plt.tight_layout()
st.pyplot(fig_s)

st.subheader("Interactive elbow and silhouette")
fig_el = go.Figure()
fig_el.add_trace(go.Scatter(x=K_values, y=wcss, mode='lines+markers', name='WCSS'))
fig_el.update_layout(title='Elbow Method', xaxis_title='K', yaxis_title='WCSS')
st.plotly_chart(fig_el)

# ---------------- step 5/6: kmeans + metrics ----------------
st.header("5 & 6. K-Means and cluster quality for K = " + str(chosen_k))
kmeans = KMeans(n_clusters=chosen_k, n_init=10, random_state=42)
cluster_labels = kmeans.fit_predict(X_scaled)

c1, c2, c3 = st.columns(3)
c1.metric("Silhouette (higher better)", round(silhouette_score(X_scaled, cluster_labels), 3))
c2.metric("Davies-Bouldin (lower better)", round(davies_bouldin_score(X_scaled, cluster_labels), 3))
c3.metric("Calinski-Harabasz (higher better)", round(calinski_harabasz_score(X_scaled, cluster_labels), 1))
st.write("Cluster sizes")
st.dataframe(pd.Series(cluster_labels).value_counts().sort_index().rename("points"))

# ---------------- step 7/9: comparison table ----------------
st.header("7 & 9. Comparison for different K")
rows = []
for k in range(2, 9):
    lab = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X_scaled)
    rows.append([k,
                 silhouette_score(X_scaled, lab),
                 davies_bouldin_score(X_scaled, lab),
                 calinski_harabasz_score(X_scaled, lab)])
results = pd.DataFrame(rows, columns=['K', 'Silhouette', 'Davies_Bouldin', 'Calinski_Harabasz'])
st.dataframe(results.round(3), hide_index=True)

best_sil = int(results.loc[results['Silhouette'].idxmax(), 'K'])
best_dbi = int(results.loc[results['Davies_Bouldin'].idxmin(), 'K'])
best_chi = int(results.loc[results['Calinski_Harabasz'].idxmax(), 'K'])
st.write("Best K by Silhouette:", best_sil, "| by Davies-Bouldin:", best_dbi, "| by Calinski-Harabasz:", best_chi)
if best_sil == best_dbi == best_chi:
    st.success("All three metrics agree: best K = " + str(best_sil))
else:
    st.info("Metrics disagree - use domain knowledge to decide.")

fig2 = plt.figure(figsize=(14, 4))
plt.subplot(1, 3, 1)
plt.plot(results['K'], results['Silhouette'], 'go-')
plt.xlabel('K'); plt.ylabel('Silhouette'); plt.title('Higher is better'); plt.grid(True)
plt.subplot(1, 3, 2)
plt.plot(results['K'], results['Davies_Bouldin'], 'ro-')
plt.xlabel('K'); plt.ylabel('Davies-Bouldin'); plt.title('Lower is better'); plt.grid(True)
plt.subplot(1, 3, 3)
plt.plot(results['K'], results['Calinski_Harabasz'], 'bo-')
plt.xlabel('K'); plt.ylabel('Calinski-Harabasz'); plt.title('Higher is better'); plt.grid(True)
plt.tight_layout()
st.pyplot(fig2)


norm = results.set_index('K').copy()
norm['Davies_Bouldin'] = -norm['Davies_Bouldin']
norm = (norm - norm.min()) / (norm.max() - norm.min())
fig_hm = plt.figure(figsize=(8, 3.5))
sns.heatmap(norm.T, annot=True, fmt='.2f', cmap='YlGnBu')
plt.title('Scores scaled 0-1 (1 = best K for that metric)')
st.pyplot(fig_hm)

# ---------------- step 8: PCA plot ----------------
st.header("8. Cluster visualisation (PCA)")
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
st.write("Variance explained by PC1 and PC2:", pca.explained_variance_ratio_.round(3).tolist())

fig3 = plt.figure(figsize=(7, 5))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=cluster_labels, cmap='viridis', s=40)
centers_pca = pca.transform(kmeans.cluster_centers_)
plt.scatter(centers_pca[:, 0], centers_pca[:, 1], c='red', marker='X', s=200, label='Centroids')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('K-Means clusters (K = ' + str(chosen_k) + ')')
plt.legend()
st.pyplot(fig3)


pca_full = PCA().fit(X_scaled)
fig_sc = plt.figure(figsize=(8, 4))
plt.bar(range(1, 14), pca_full.explained_variance_ratio_, label='Each component')
plt.plot(range(1, 14), np.cumsum(pca_full.explained_variance_ratio_), 'ro-', label='Cumulative')
plt.xlabel('Principal component')
plt.ylabel('Variance explained')
plt.title('PCA scree plot')
plt.legend()
st.pyplot(fig_sc)

plot_df = pd.DataFrame({'PC1': X_pca[:, 0], 'PC2': X_pca[:, 1],
                        'Cluster': cluster_labels.astype(str),
                        'Alcohol': X['alcohol'].values, 'Proline': X['proline'].values})
fig_2d = px.scatter(plot_df, x='PC1', y='PC2', color='Cluster', hover_data=['Alcohol', 'Proline'],
                    title='Interactive PCA scatter (hover over a point)')
st.plotly_chart(fig_2d)

pca3 = PCA(n_components=3)
X_pca3 = pca3.fit_transform(X_scaled)
fig_3d = px.scatter_3d(x=X_pca3[:, 0], y=X_pca3[:, 1], z=X_pca3[:, 2], color=cluster_labels.astype(str),
                       labels={'x': 'PC1', 'y': 'PC2', 'z': 'PC3', 'color': 'Cluster'},
                       title='3D PCA view (rotate with the mouse)')
st.plotly_chart(fig_3d)

# ---------------- step 10: interpretation ----------------
st.header("10. Cluster profile (average feature values)")
X_profile = X.copy()
X_profile['cluster'] = cluster_labels
st.dataframe(X_profile.groupby('cluster').mean().round(2).T)

st.write("Sanity check only (real wine class was NOT used in training):")
st.dataframe(pd.crosstab(cluster_labels, labels_true, rownames=['cluster'], colnames=['real class']))


centers = pd.DataFrame(kmeans.cluster_centers_, columns=X.columns)
fig_c = plt.figure(figsize=(13, 3.5))
sns.heatmap(centers, annot=True, fmt='.1f', cmap='RdBu_r', center=0)
plt.ylabel('Cluster')
plt.title('Cluster centres (standardized units)')
st.pyplot(fig_c)

fig_r = go.Figure()
for i in range(chosen_k):
    values = centers.iloc[i].tolist()
    fig_r.add_trace(go.Scatterpolar(r=values + [values[0]], theta=list(X.columns) + [X.columns[0]], name='Cluster ' + str(i)))
fig_r.update_layout(title='Radar chart of cluster centres', height=600)
st.plotly_chart(fig_r)

violin_df = X.copy()
violin_df['Cluster'] = cluster_labels
fig_v = plt.figure(figsize=(16, 4))
for i, col in enumerate(['alcohol', 'flavanoids', 'color_intensity', 'proline']):
    plt.subplot(1, 4, i + 1)
    sns.violinplot(data=violin_df, x='Cluster', y=col)
    plt.title(col)
plt.tight_layout()
st.pyplot(fig_v)

st.subheader("Limitations of the metrics")
st.write("""
1. Silhouette prefers round, equal-sized clusters and is slow on big data.
2. Davies-Bouldin uses only centroids, so it assumes round clusters too.
3. Calinski-Harabasz favours K-Means style (spherical) clusters.
4. All three are internal metrics - they never use true labels, so a good score does not prove the clusters are meaningful.
5. The metrics can disagree, and the elbow is subjective.
6. Hopkins is random, so its value changes slightly each run.
7. The PCA plot shows only 2 of 13 dimensions.
""")
