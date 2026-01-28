from sklearn.cluster import kmeans_plusplus
import numpy as np
from sklearn.base import ClusterMixin, BaseEstimator
from scipy.spatial.distance import cdist as dist
import random
from operator import itemgetter



class KMeans(ClusterMixin, BaseEstimator):


    def __init__(self, n_clusters, no_of_iterations, random_state=None):
        self.n_clusters = n_clusters
        self.no_of_iterations = no_of_iterations
        self.labels = None
        self.cluster_centers = None
        self.random_state = random_state

    def fit(self,X):
        self._rng = np.random.default_rng(self.random_state)


        centroids, _ = kmeans_plusplus(X, n_clusters=self.n_clusters, random_state=self.random_state)
        centroids = list(centroids)

        it = 0
        while it < self.no_of_iterations:

        
            #przypisz
            new_labels = []
            for x in X:
                smallest_distance = float('inf')
                cluster = None
                for idx, c in enumerate(centroids):
                    contender_distance = np.linalg.norm(x - c)
                    if contender_distance < smallest_distance:
                        smallest_distance = contender_distance
                        cluster = idx
                new_labels.append(cluster)
                
            self.labels = new_labels
            
            #zaktualizuj klastry
            for idx in range(len(centroids)):

                points_in_cluster = [X[i] for i, label in enumerate(self.labels) if label == idx]
            
                if len(points_in_cluster) > 0:
                    centroids[idx] = np.mean(points_in_cluster, axis=0)
                else:
                    centroids[idx] = X[self._rng.integers(len(X))]
            
            self.cluster_centers = centroids
            it+=1

        return self


