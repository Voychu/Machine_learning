from sklearn.cluster import kmeans_plusplus
import numpy as np
from sklearn.base import ClusterMixin, BaseEstimator
from scipy.spatial.distance import cdist as dist
import random



class COPKMeans(ClusterMixin, BaseEstimator):


    def __init__(self, n_clusters, no_of_iterations, random_state):
        self.n_clusters = n_clusters
        self.no_of_iterations = no_of_iterations
        self.labels = None
        self.cluster_centers = None
        self.random_state = random_state

    def fit(self,X,C):
        self._rng = np.random.default_rng(self.random_state)

        centroids, _ = kmeans_plusplus(X, n_clusters=self.n_clusters)
        centroids = list(centroids)

        it = 0
        while it < self.no_of_iterations:

        
            #przypisz
            new_labels = np.full(X.shape[0], fill_value=-1)
            for i,x in enumerate(X):
                smallest_distance = float('inf')
                best_cluster = None
                for idx, c in enumerate(centroids):
                    contender_distance = np.linalg.norm(x - c)
                    if contender_distance < smallest_distance:
                        if not self.violate_constraints(i, idx, new_labels, C):
                            smallest_distance = contender_distance
                            best_cluster = idx
                
                if best_cluster is None:
                    new_labels[i] = np.argmin([np.linalg.norm(x - c) for c in centroids])
                else:
                    new_labels[i] = best_cluster
               
                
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

    def violate_constraints(self,point_idx,cluster_idx,labels,C):

            n = C.shape[0]
            for k in range(n):
                row, col = (point_idx, k) if point_idx < k else (k, point_idx)    
                constraint = C[row, col] if row != col else 0

                if constraint==0:
                    continue

                other_label = labels[k]
                
                if other_label == None:
                    continue

                if constraint==1:
                    if other_label != cluster_idx:
                        return True

                if constraint==-1:
                    if other_label == cluster_idx:
                        return True

            return False