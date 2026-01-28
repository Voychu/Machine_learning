from sklearn.cluster import kmeans_plusplus
import numpy as np
from sklearn.base import ClusterMixin, BaseEstimator
from scipy.spatial.distance import cdist as dist
import random
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import SpectralClustering


class BCKMeans(ClusterMixin,BaseEstimator):


    def __init__(self, n_clusters, no_of_iterations, weight=1, init_type='KMPP', random_state = None):
        self.n_clusters = n_clusters
        self.no_of_iterations = no_of_iterations
        self.labels = None
        self.cluster_centers = None
        self.weight=weight
        self.random_state=random_state
        self.init_type = init_type
        self.random_state = random_state

    def fit(self,X,C,C_set, T=30):
        self._rng = np.random.default_rng(self.random_state)


        K = self.outer_loop(C_set,C,X,T)
        sc = SpectralClustering(n_clusters=self.n_clusters, affinity='precomputed', assign_labels='kmeans', random_state=self.random_state) #random_state?
        self.labels = sc.fit_predict(K)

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
        idx = np.random.choice(len(X), self.n_clusters, replace=False)
        return X[idx]

    

    def main_loop(self,C_set,C,X): #ew cluster_centers do zwrotu


        
        if self.init_type == 'NEIGHBORHOOD':
            self.cluster_centers = self.initialize_clusters(C,X,self.n_clusters) 
        elif self.init_type == 'KMPP':
            self.cluster_centers = self.initialize_clusters_kmpp(X) 
        else: #random
            self.cluster_centers = self.initialize_clusters_random(X)


        it = 0
        while it < self.no_of_iterations:

            new_labels = np.full(X.shape[0], fill_value=-2)
            
            C_set_sorted = sorted(C_set, key=lambda c: c[3], reverse=True)
            for constraint in C_set_sorted: #i,j,ML/CL,prio - pierwotnie takie amo więc przechodze normalnie (potem sort po 3?)
                
                if (new_labels[constraint[0]] == -2)  and (new_labels[constraint[1]] == -2): #-2 - nieprzypisany
                    
                    #di_distances = dist(X[constraint[0]], self.cluster_centers)
                    di_distances = []
                    x = X[constraint[0]]
                    for i in range(len(self.cluster_centers)):
                        di_distances.append(np.linalg.norm(x - self.cluster_centers[i]))
                    closest_di_distance = np.argmin(di_distances)
                    #dj_distances = dist(X[constraint[1]], self.cluster_centers)
                    dj_distances = []
                    x = X[constraint[1]]
                    for i in range(len(self.cluster_centers)):
                        dj_distances.append(np.linalg.norm(x - self.cluster_centers[i]))
                    closest_dj_distance = np.argmin(dj_distances)

                    if(constraint[2] == 1):
                        if di_distances[closest_di_distance] <= dj_distances[closest_dj_distance]:
                            new_labels[constraint[0]] = closest_di_distance
                            new_labels[constraint[1]] = closest_di_distance
                        else:
                            new_labels[constraint[0]] = closest_dj_distance
                            new_labels[constraint[1]] = closest_dj_distance
                    elif(constraint[2] == -1):
                        if closest_di_distance != closest_dj_distance:
                            new_labels[constraint[0]] = closest_di_distance
                            new_labels[constraint[1]] = closest_dj_distance
                        else: #c_i == c_i

                            second_di = np.argsort(di_distances)[1]
                            second_dj = np.argsort(dj_distances)[1]

                            if di_distances[closest_di_distance] <= dj_distances[closest_dj_distance]:
                                new_labels[constraint[0]] = closest_di_distance
                                new_labels[constraint[1]] = second_di 
                            else:
                                new_labels[constraint[0]] = second_dj
                                new_labels[constraint[1]] = closest_dj_distance
                elif (new_labels[constraint[0]] != -2) and (new_labels[constraint[1]] == -2):
                    closest_di_distance = new_labels[constraint[0]]
                    if(constraint[2] == 1):
                        new_labels[constraint[1]] = closest_di_distance
                    elif(constraint[2] == -1):
                        #dj_distances = dist(X[constraint[1]], self.cluster_centers)
                        dj_distances = []
                        x = X[constraint[1]]
                        for i in range(len(self.cluster_centers)):
                            dj_distances.append(np.linalg.norm(x - self.cluster_centers[i]))
                        dj_distances_sorted = np.argsort(dj_distances)
                        for ds in dj_distances_sorted:
                            if ds == closest_di_distance:
                                continue
                            else:
                                new_labels[constraint[1]] = ds
                                break
                elif (new_labels[constraint[0]] == -2) and (new_labels[constraint[1]] != -2):
                    closest_dj_distance = new_labels[constraint[1]]
                    if(constraint[2] == 1):
                        new_labels[constraint[0]] = closest_dj_distance
                    elif(constraint[2] == -1):
                        #di_distances = dist(X[constraint[0]], self.cluster_centers)
                        di_distances = []
                        x = X[constraint[0]]
                        for i in range(len(self.cluster_centers)):
                            di_distances.append(np.linalg.norm(x - self.cluster_centers[i]))
                        di_distances_sorted = np.argsort(di_distances)
                        for ds in di_distances_sorted:
                            if ds == closest_dj_distance:
                                continue
                            else:
                                new_labels[constraint[0]] = ds
                                break
                else:
                    continue

            for id,x in enumerate(X):

                if new_labels[id] == -2:
                    #x_distances = dist(x,self.cluster_centers)
                    x_distances = []
                    for i in range(len(self.cluster_centers)):
                        x_distances.append(np.linalg.norm(x - self.cluster_centers[i]))
                    new_labels[id] = np.argmin(x_distances)
            
            centroids = np.zeros_like(self.cluster_centers)
            for idx in range(len(centroids)):

                points_in_cluster = [X[i] for i, label in enumerate(new_labels) if label == idx]
            
                if len(points_in_cluster) > 0:
                    centroids[idx] = np.mean(points_in_cluster, axis=0)
                else:
                    centroids[idx] = X[self._rng.integers(len(X))]
            
            self.cluster_centers = centroids
            it +=1
        
        return new_labels


    def outer_loop(self, C_set, C,X, T):

        n = X.shape[0]
        K = np.zeros(shape=(n,n))
        
        for t in range(T):
            new_labels = self.main_loop(C_set,C,X)

            K_t = np.zeros(shape=(n,n))

            for i in range(n):
                for j in range(n): #tu zobacz czy możesz tylko górną połowę
                    if new_labels[i] == new_labels[j]:
                        K_t[i,j] = 1

            error_rate_denominator = np.sum(constraint[3] for constraint in C_set)
            error_rate_numerator = 0

            for constraint in C_set:
                if constraint[2]==1 and K_t[constraint[0],constraint[1]] == 0:
                    error_rate_numerator += constraint[3]
                elif constraint[2]==-1 and K_t[constraint[0],constraint[1]] == 1:
                    error_rate_numerator += constraint[3]

            error_rate = error_rate_numerator / error_rate_denominator

            if error_rate == 0:
                learner_importance = 100 #coś dużego
                K += learner_importance * K_t
                #print(f"Idealna klasteryzacja - iteracja {t}, koniec. licznik = {error_rate_numerator}, mianownik={error_rate_denominator}")
                break
            elif error_rate >= 0.5:
                learner_importance = 0
                break
            else:
                learner_importance = 0.5 * np.log((1-error_rate)/error_rate)
                for constraint in C_set:
                    constraint[3] = constraint[3] * np.exp(-learner_importance*constraint[2]*(2*K_t[constraint[0],constraint[1]]-1))
                K += learner_importance*K_t
        return K
    
#czy w iteracjach jest szybsy/wolniejszy
#jak się zachowuje na rzeczywistych
#czy jest lepszy od referencyjnych
#zbiór, 1 iteracja losowo ograniczenia - każdy z algorytmów na tyhc samych ograniczeniach, kolejna iteracja na tych samych, potem zwiększ procent ograniczeń itd.
#gdzie jest próg który ma sens i generowanie ograniczeń
#na irisie, na digitsach
#jak wpływa
#wpływ ile jest ograniczeń przede wszystkim
#metoda inicjalizacji
#te rodzaje ograniczeń
