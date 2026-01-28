from sklearn.cluster import kmeans_plusplus
import numpy as np
from sklearn.base import ClusterMixin, BaseEstimator
from scipy.spatial.distance import cdist as dist
import random
from scipy.sparse.csgraph import connected_components




class PCKMeans(ClusterMixin,BaseEstimator):


    def __init__(self, n_clusters, no_of_iterations, weight=1, init_type='KMPP', random_state=None):
        self.n_clusters = n_clusters
        self.no_of_iterations = no_of_iterations
        self.labels = None
        self.cluster_centers = None
        self.weight=weight
        self.init_type = init_type
        self.random_state = random_state


    def fit(self,X,C):
        self._rng = np.random.default_rng(self.random_state)


        if self.init_type == 'NEIGHBORHOOD':
            self.cluster_centers = self.initialize_clusters(C,X,self.n_clusters) 
        elif self.init_type == 'KMPP':
            self.cluster_centers = self.initialize_clusters_kmpp(X) 
        else: #random
            self.cluster_centers = self.initialize_clusters_random(X)


        it = 0
        while it < self.no_of_iterations:

        
            #przypisz
            new_labels = self.assign_clusters(X,C)
            self.labels = new_labels
            
            #zaktualizuj klastry
            centroids = np.zeros_like(self.cluster_centers)
            for idx in range(len(centroids)):

                points_in_cluster = [X[i] for i, label in enumerate(self.labels) if label == idx]
            
                if len(points_in_cluster) > 0:
                    centroids[idx] = np.mean(points_in_cluster, axis=0)
                else:
                    centroids[idx] = random.choice(X)
            
            self.cluster_centers = centroids
            it+=1
        return self
    
    def initialize_clusters(self,C, X,n_clusters): #wersja uproszczona - zakłada że scc będzie zawsze >= od liczby klastrów. w.p.p. trzeba rozszerzyć o kod na podstawie Basu 2004
        n_sub, labels = connected_components((C == 1), directed=False, return_labels=True)
        sub_sizes = np.bincount(labels)
        center_ind = np.argsort(sub_sizes)[::-1][:n_clusters]

        assert(len(center_ind) == n_clusters)

        return np.array([X[labels == _].mean(axis=0) for _ in center_ind])

    def initialize_clusters_kmpp(self,X):
        centroids, _ = kmeans_plusplus(X, n_clusters=self.n_clusters, random_state = self.random_state)
        centroids = list(centroids)
        return centroids
    
    def initialize_clusters_random(self,X):
        idx = self._rng.choice(len(X), size=self.n_clusters, replace=False)
        return X[idx]

    

    def assign_clusters(self, X, C):
        prev_labels = (
            self.labels
            if self.labels is not None
            else np.full(X.shape[0], -1)
        )

        labels = np.empty(X.shape[0], dtype=int)

        for i in range(len(X)):
            labels[i] = np.argmin([
                0.5 * np.sum((X[i] - self.cluster_centers[j]) ** 2)
                + np.sum(prev_labels[C[i] == 1] != j)
                + np.sum(prev_labels[C[i] == -1] == j)
                for j in range(self.n_clusters)
            ])

        return labels